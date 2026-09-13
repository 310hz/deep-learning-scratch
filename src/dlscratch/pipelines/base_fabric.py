import os
from pathlib import Path
from datetime import datetime
from zoneinfo import ZoneInfo
from abc import ABC, abstractmethod
from importlib import import_module
from collections import OrderedDict
from types import SimpleNamespace

import torch
from torch.accelerator import current_accelerator
from torchdata.stateful_dataloader import StatefulDataLoader
from lightning.fabric import Fabric
from transformers import get_cosine_schedule_with_warmup
from datasets.distributed import split_dataset_by_node
from automuon import get_muon_and_adam
from safetensors.torch import save_file
import wandb
from dotenv import load_dotenv
from tqdm import tqdm


DPATH_CHECKPOINTS = Path("checkpoints")
MODULE_MODELS = "dlscratch.models"
FNAME_STATE = "state.pth"
FNAME_MODEL = "model.safetensors"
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
        **kwargs, # for fabric compatibility
    ):
        self.fabric = Fabric(
            accelerator=accelerator,
            devices=devices,
            strategy=strategy,
        )
        self.fabric.launch()

        self.fabric.seed_everything(seed)
        self.seed = seed
        self.is_master = self.fabric.is_global_zero

        self.start_time = datetime.now(tz=ZoneInfo("Asia/Tokyo"))
        self.setup_checkpoint(dpath_ckpt)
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
        self.scaler = torch.amp.GradScaler()
        self.train_loader, self.test_loader = self.get_dataloader(test_stream)
        self.metrics = self.get_metrics(prefix="train/")
        self.now_steps = 0
        self.wandb_id = None

        self.load_state_dict()

        self.model, self.optimizer_muon, self.optimizer_adam = self.fabric.setup(
            self.model, self.optimizer_muon, self.optimizer_adam
        )
        self.train_loader, self.test_loader = self.fabric.setup_dataloaders(
            self.train_loader, self.test_loader
        )

        self.set_wandb()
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
                loss_scaled = self.scaler.scale(loss / self.grad_accum_steps)
                self.fabric.backward(loss_scaled)

                if now.is_updating_step:
                    self.scaler.unscale_(self.optimizer_muon)
                    self.scaler.unscale_(self.optimizer_adam)
                    torch.nn.utils.clip_grad_norm_(
                        self.model.parameters(), self.max_grad_norm
                    )
                    self.scaler.step(self.optimizer_muon)
                    self.scaler.step(self.optimizer_adam)
                    self.scaler.update()
                    self.optimizer_muon.zero_grad()
                    self.optimizer_adam.zero_grad()
                    self.scheduler_muon.step()
                    self.scheduler_adam.step()

                if now.is_logging_step:
                    self.logging({ "loss": loss.item() })
                    self.logging(self.metrics.compute())

                if now.is_evaluating_step:
                    self.model.eval()
                    self.logging(self.evaluate())
                    self.model.train()

                if now.is_saving_step:
                    if self.is_master:
                        self.save_checkpoint(snapshot=True)

                if now.is_last:
                    is_running = False
                    break

        self.fabric.print("Training finished.")
        if self.fabric.is_global_zero:
            self.wandb_run.finish()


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
            self.state_dict = None
            self.resume = False
        else:
            dpath_ckpt = Path(dpath_ckpt)
            assert dpath_ckpt.exists(),\
                f"The checkpoint directory {dpath_ckpt} does not exist."

            latest_ckpt = dpath_ckpt / FNAME_STATE
            self.state_dict = torch.load(latest_ckpt, map_location=CPU)
            self.resume = True
        self.dpath_ckpt = dpath_ckpt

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
            self.scaler.load_state_dict(state_dict["scaler"])
            self.train_loader.load_state_dict(state_dict["train_loader"])
            self.now_steps = state_dict["now_steps"]
            self.wandb_id = state_dict["wandb_id"]

    def set_wandb(self):
        if self.fabric.is_global_zero:
            name_default = (
                f"[{self.config.model.name}] "
                f"{self.start_time.strftime('%Y-%m-%d %H:%M')}"
            )
            self.wandb_run = wandb.init(
                project=os.getenv("WANDB_PROJECT_NAME"),
                group=self.config.task.name,
                tags=[self.config.model.name, self.config.task.name],
                name=self.config.train.wandb_run or name_default,
                id=self.wandb_id,
                config=self.config,
                resume="allow",
            )

    def show_train_info(self):
        if self.is_master:
            n_params = sum(p.numel() for p in self.model.parameters())
            print(f"Model: {self.config.model.name}")
            print(f"Number of parameters: {n_params:,}")
            print(f"Number of devices: {self.world_size}")
            if self.resume:
                print(f"Resumed from checkpoint at {self.dpath_ckpt}")
            else:
                print(f"Checkpoints will be saved to {self.dpath_ckpt}")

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
        if self.is_master:
            self.wandb_run.log(data, step=self.now_steps)
            self.save_checkpoint()

    @torch.no_grad()
    def evaluate(self):
        metrics = self.get_metrics(prefix="test/")
        for batch in self.test_loader:
            predicts, targets = self.forward(batch)
            metrics.update(predicts, targets)
        result = metrics.compute()
        return result

    def save_checkpoint(self, snapshot=False):
        model_state_dict = self.model.state_dict()
        correct_model_state_dict = OrderedDict()
        for key, value in model_state_dict.items():
            key = key.replace("_orig_mod.", "")
                # If the model is wrapped with `torch.compile`,
                # "_orig_mod." is appended to the key
            key = key.replace("module.", "")
                # If the model is wrapped with `DDP`,
                # "module." is appended to the key
            correct_model_state_dict[key] = value

        save_file(correct_model_state_dict, self.dpath_ckpt / FNAME_MODEL)

        state_dict = {
            "model": correct_model_state_dict,
            "now_steps": self.now_steps,
            "config": self.config.asdict(),
            "optimizer_muon": self.optimizer_muon.state_dict(),
            "optimizer_adam": self.optimizer_adam.state_dict(),
            "scheduler_muon": self.scheduler_muon.state_dict(),
            "scheduler_adam": self.scheduler_adam.state_dict(),
            "scaler": self.scaler.state_dict(),
            "train_loader": self.train_loader.state_dict(),
            "wandb_id": self.wandb_run.id,
        }
        torch.save(state_dict, self.dpath_ckpt / FNAME_STATE)

        if snapshot:
            fname_snapshot = f"{self.now_steps:0{len(str(self.total_steps))}d}.pth"
            fpath_snapshot = self.dpath_ckpt / fname_snapshot
            torch.save(state_dict, fpath_snapshot)
