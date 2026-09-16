import os
from pathlib import Path
from datetime import datetime
from zoneinfo import ZoneInfo
from abc import ABC, abstractmethod
from importlib import import_module
from types import SimpleNamespace

import torch
from torch.accelerator import current_accelerator
from torchdata.stateful_dataloader import StatefulDataLoader
from lightning.fabric import Fabric
from lightning.fabric.loggers import WandbLogger
from transformers import get_cosine_schedule_with_warmup
from datasets.distributed import split_dataset_by_node
from automuon import get_muon_and_adam
from dotenv import load_dotenv
from tqdm import tqdm

DPATH_CHECKPOINTS = Path("checkpoints")
MODULE_MODELS = "dlscratch.models"
FNAME_STATE = "state.ckpt"
CPU = torch.device("cpu")
EXCLUDE_MUON_LABELS = ["pe", "embed", "head", "norm"]

load_dotenv()


class Pipeline(ABC):
    def __init__(self, config):
        self.config = config

    def train(
        self,
        dpath_ckpt=None,
        seed=0,
        test_stream=False,
        accelerator="auto",
        devices="auto",
        strategy="auto",
    ):
        self.start_time = datetime.now(tz=ZoneInfo("Asia/Tokyo"))
        self.setup_checkpoint(dpath_ckpt)

        self.logger = self.get_logger()
        self.fabric = Fabric(
            accelerator=accelerator,
            devices=devices,
            strategy=strategy,
            precision="bf16-mixed",
            loggers=self.logger,
        )
        self.fabric.launch()

        self.fabric.seed_everything(seed)
        self.seed = seed
        self.is_master = self.fabric.is_global_zero
        self.world_size = self.fabric.world_size
        self.is_dist = self.world_size >= 2
        self.global_rank = self.fabric.global_rank
        self.setup_config()
        self.fabric.print("Training started.")

        self.model = self.get_model()
        if self.fabric.device.type == "cuda":
            self.model = torch.compile(self.model)
        self.optimizer_muon, self.optimizer_adam = get_muon_and_adam(
            self.model.named_parameters(),
            muon_args=self.config.train.muon,
            adam_args=self.config.train.adam,
            rule=lambda name, param: (
                all([label not in name for label in EXCLUDE_MUON_LABELS])
            ),
        )
        self.scheduler_muon = get_cosine_schedule_with_warmup(
            self.optimizer_muon,
            num_warmup_steps=self.warmup_steps,
            num_training_steps=self.scheduler_steps,
        )
        self.scheduler_adam = get_cosine_schedule_with_warmup(
            self.optimizer_adam,
            num_warmup_steps=self.warmup_steps,
            num_training_steps=self.scheduler_steps,
        )
        self.train_loader, self.test_loader = self.get_dataloader(test_stream)
        self.metrics = self.get_metrics(prefix="train/")
        self.load_state_dict()

        self.model, self.optimizer_muon, self.optimizer_adam = self.fabric.setup(
            self.model, self.optimizer_muon, self.optimizer_adam
        )
        self.train_loader, self.test_loader = self.fabric.setup_dataloaders(
            self.train_loader, self.test_loader
        )

        self.show_train_info()
        self.model.train()
        is_running = True
        pbar = tqdm(total=self.total_steps, disable=not self.is_master)
        pbar.n = self.now_steps
        pbar.refresh()

        while is_running:
            for batch in self.train_loader:
                pbar.update()
                self.now_steps += 1
                now = self.check_now()

                with self.fabric.no_backward_sync(
                    self.model,
                    enabled=not now.is_updating_step
                ):
                    predicts, targets = self.forward(batch)
                    self.metrics.update(predicts, targets)
                    loss = self.loss_fn(predicts, targets)
                self.fabric.backward(loss / self.grad_accum_steps)

                if now.is_updating_step:
                    torch.nn.utils.clip_grad_norm_(
                        self.model.parameters(), self.max_grad_norm
                    )
                    self.optimizer_muon.zero_grad()
                    self.optimizer_adam.zero_grad()
                    self.scheduler_muon.step()
                    self.scheduler_adam.step()

                if now.is_logging_step:
                    self.logging({ "loss": loss })
                    self.logging(self.metrics.compute())

                if now.is_evaluating_step:
                    self.model.eval()
                    self.logging(self.evaluate())
                    self.model.train()
                    self.save_checkpoint()

                if now.is_saving_step:
                    self.save_checkpoint(snapshot=True)

                if now.is_last:
                    is_running = False
                    break

        self.fabric.print("Training finished.")


    def setup_inference(self, params=None):
        self.device = current_accelerator(check_available=True) or CPU
        self.model = self.get_model()
        self.model = self.model.to(self.device)
        if params:
            self.model.load_state_dict(params)
        self.n_params = sum(p.numel() for p in self.model.parameters())


    @abstractmethod
    def get_dataset(self, test_stream=False):
        pass

    @abstractmethod
    def get_metrics(self, prefix=""):
        pass

    @abstractmethod
    def forward(self, batch):
        pass

    @abstractmethod
    def loss_fn(self, predicts, targets):
        pass


    def setup_checkpoint(self, dpath_ckpt):
        if dpath_ckpt is None:
            datestr = self.start_time.strftime("%Y%m%d_%H%M%S")
            dpath_ckpt = DPATH_CHECKPOINTS / datestr
            dpath_ckpt.mkdir(parents=True, exist_ok=True)
            self.now_steps = 0
            self.wandb_id = None
            self.resume = False
        else:
            dpath_ckpt = Path(dpath_ckpt)
            self.fpath_ckpt = dpath_ckpt / FNAME_STATE
            assert dpath_ckpt.exists(), f"The checkpoint directory {dpath_ckpt} does not exist."
            assert self.fpath_ckpt.exists(), f"The checkpoint file {self.fpath_ckpt} does not exist."

            state_dict = torch.load(self.fpath_ckpt, map_location=CPU)
            self.now_steps = state_dict["now_steps"]
            self.wandb_id = state_dict["wandb_id"]
            self.resume = True
        self.dpath_ckpt = dpath_ckpt

    def get_logger(self):
        name_default = (
            f"[{self.config.model.name}] "
            f"{self.start_time.strftime('%Y-%m-%d %H:%M')}"
        )
        logger = WandbLogger(
            project=os.getenv("WANDB_PROJECT_NAME"),
            group=self.config.task.name,
            tags=[self.config.model.name, self.config.task.name],
            name=self.config.train.wandb_run or name_default,
            id=self.wandb_id,
            config=self.config,
            resume="allow",
        )
        return logger

    def setup_config(self):
        ct = self.config.train # alias
        self.total_steps = ct.total_steps
        self.grad_accum_steps = ct.grad_accum_steps
        self.scheduler_steps = ct.total_steps // ct.grad_accum_steps
        self.warmup_steps = int(ct.warmup_ratio * self.scheduler_steps)
        self.max_grad_norm = ct.max_grad_norm
        self.log_interval = ct.log_interval
        self.eval_interval = ct.eval_interval
        self.save_interval = ct.save_interval

    def get_model(self):
        cls = getattr(import_module(f"{MODULE_MODELS}"), self.config.model.name)
        arch = self.config.model.arch or {}
        model = cls(**arch)
        return model

    def get_dataloader(self, test_stream):
        ds_train, ds_test = self.get_dataset(test_stream)
        train_loader = StatefulDataLoader(
            ds_train,
            batch_size=self.config.train.batch_size,
            pin_memory=True,
        )
        test_loader = StatefulDataLoader(
            ds_test,
            batch_size=self.config.train.batch_size,
            pin_memory=True,
        )
        return train_loader, test_loader

    def partition_dataset(self, dataset, shuffle=False): # for use by subclasses
        if shuffle:
            dataset = dataset.shuffle(buffer_size=10000, seed=self.seed)
        if (self.world_size >= 2) and (self.global_rank is not None):
            dataset = split_dataset_by_node(
                dataset,
                rank=self.global_rank,
                world_size=self.world_size,
            )
        return dataset

    def load_state_dict(self):
        if state_dict := self.state_dict:
            self.model.load_state_dict(state_dict["model"])
            self.optimizer_muon.load_state_dict(state_dict["optimizer_muon"])
            self.optimizer_adam.load_state_dict(state_dict["optimizer_adam"])
            self.scheduler_muon.load_state_dict(state_dict["scheduler_muon"])
            self.scheduler_adam.load_state_dict(state_dict["scheduler_adam"])
            self.now_steps = state_dict["now_steps"]
            self.wandb_id = state_dict["wandb_id"]

            train_loader_state = state_dict["train_loader"]
            assert len(train_loader_state) == self.world_size, (
                f"train_loader_state has length {len(train_loader_state)}, "
                f"but world_size is {self.world_size}."
            )
            self.train_loader.load_state_dict(
                train_loader_state[self.global_rank]
            )

    def show_train_info(self):
        n_params = sum(p.numel() for p in self.model.parameters())
        self.fabric.print(f"Model: {self.config.model.name}")
        self.fabric.print(f"Number of parameters: {n_params:,}")
        self.fabric.print(f"Number of devices: {self.fabric.world_size}")
        if self.resume:
            self.fabric.print(f"Resumed from checkpoint at {self.dpath_ckpt}")
        else:
            self.fabric.print(f"Checkpoints will be saved to {self.dpath_ckpt}")

    def check_now(self):
        is_last = self.now_steps >= self.total_steps
        if is_last:
            is_updating_step = True
            is_logging_step = True
            is_evaluating_step = True
            is_saving_step = self.save_interval is not None
        else:
            is_updating_step = self.now_steps % self.grad_accum_steps == 0
            is_logging_step = self.now_steps % self.log_interval == 0
            is_evaluating_step = self.now_steps % self.eval_interval == 0
            is_saving_step = (
                self.save_interval
                and self.now_steps % self.save_interval == 0
            )
        now = SimpleNamespace(
            is_last=is_last,
            is_updating_step=is_updating_step,
            is_logging_step=is_logging_step,
            is_evaluating_step=is_evaluating_step,
            is_saving_step=is_saving_step,
        )
        return now

    def logging(self, data: dict):
        self.fabric.log_dict(data, step=self.now_steps)

    @torch.no_grad()
    def evaluate(self):
        metrics = self.get_metrics(prefix="test/")
        for batch in self.test_loader:
            predicts, targets = self.forward(batch)
            metrics.update(predicts, targets)
        result = metrics.compute()
        return result

    def save_checkpoint(self, snapshot=False):
        if self.is_dist:
            if self.is_master:
                train_loader_state = [None] * self.fabric.get_world_size()
            else:
                train_loader_state = None
            torch.distributed.gather_object(
                self.train_loader.state_dict(),
                train_loader_state,
                dst=0,
            )
        else:
            train_loader_state = [self.train_loader.state_dict()]

        if not self.is_master:
            return

        state = {
            "model": self.model,
            "optimizer_muon": self.optimizer_muon,
            "optimizer_adam": self.optimizer_adam,
            "scheduler_muon": self.scheduler_muon.state_dict(),
            "scheduler_adam": self.scheduler_adam.state_dict(),
            "now_steps": self.now_steps,
            "config": self.config.asdict(),
            "wandb_id": self.logger.experiment.id
        }
        self.fabric.save(self.dpath_ckpt / FNAME_STATE, state)

        if snapshot:
            fname = f"{self.now_steps:0{len(str(self.total_steps))}d}.pth"
            self.fabric.save(self.dpath_ckpt / fname, state)
