import torch
import torch.nn.functional as F
from torch.utils.data import IterableDataset
from transformers import PreTrainedTokenizerFast
from datasets import load_dataset

from ..base import Pipeline
from ..metrics import NamedMetric, CrossEntropy, Perplexity


class TextDataset(IterableDataset):
    def __init__(self, ds, tokenizer, max_length):
        self.ds = ds
        self.tokenizer = tokenizer
        self.max_length = max_length
        self.buf_token_ids = []
        self.buf_seq_ids = []
        self.seq_id = 0

    def __iter__(self):
        self.buf_token_ids = []
        self.buf_seq_ids = []
        self.seq_id = 0

        for text in self.ds["text"]:
            ids = self.tokenizer.encode(text, add_special_tokens=False)
            ids.insert(0, self.tokenizer.bos_token_id)

            self.buf_token_ids.extend(ids)
            self.buf_seq_ids.extend([self.seq_id] * len(ids))
            self.seq_id += 1

            while len(self.buf_token_ids) >= self.max_length:
                token_ids = torch.tensor(self.buf_token_ids[:self.max_length])
                seq_ids = torch.tensor(self.buf_seq_ids[:self.max_length])
                self.buf_token_ids = self.buf_token_ids[self.max_length:]
                self.buf_seq_ids = self.buf_seq_ids[self.max_length:]
                yield token_ids, seq_ids

    def state_dict(self):
        return {
            "ds": self.ds.state_dict(),
            "buf_token_ids": self.buf_token_ids,
            "buf_seq_ids": self.buf_seq_ids,
            "seq_id": self.seq_id,
        }

    def load_state_dict(self, state):
        self.ds.load_state_dict(state["ds"])
        self.buf_token_ids = state["buf_token_ids"]
        self.buf_seq_ids = state["buf_seq_ids"]
        self.seq_id = state["seq_id"]


class CausalLanguageModelingPipeline(Pipeline):
    @staticmethod
    def get_tokenizer(fpath_tokenizer="trained/tokenizer.json"):
        tokenizer = PreTrainedTokenizerFast(tokenizer_file=fpath_tokenizer)
        tokenizer.add_special_tokens({
            "bos_token": "<s>",
            "eos_token": "</s>",
            "pad_token": "<pad>",
        })
        return tokenizer

    def get_dataset(self, test_stream=False):
        tokenizer = self.get_tokenizer(self.config.additional["tokenizer"])
        max_len = self.config.model.arch["max_len"]
        ds_train = load_dataset(
            "hotchpotch/fineweb-2-edu-japanese",
            "small_tokens_cleaned",
            split="train",
            streaming=True,
        )
        ds_test = load_dataset(
            "hotchpotch/fineweb-2-edu-japanese",
            "small_tokens_cleaned",
            split="test",
            streaming=test_stream,
        )
        ds_train = self.partition_dataset(ds_train, shuffle=True)
        ds_test = self.partition_dataset(ds_test)
        ds_train = TextDataset(ds_train,tokenizer, max_len)
        ds_test = TextDataset(ds_test, tokenizer, max_len)
        return ds_train, ds_test

    def get_metrics(self, prefix=""):
        return NamedMetric({
            f"{prefix}cross_entropy": CrossEntropy(),
            f"{prefix}perplexity": Perplexity(),
        })

    def _unpack_batch(self, batch):
        token_ids, seq_ids = batch
        input_ids = token_ids[:, :-1].contiguous().to(self.device)
        targets = token_ids[:, 1:].contiguous().to(self.device)
        seq_ids = seq_ids[:, :-1]
        mask = (seq_ids[:, :, None] != seq_ids[:, None, :]).to(self.device)
        return input_ids, targets, mask

    def forward(self, batch):
        input_ids, targets, attention_mask = self._unpack_batch(batch)
        predicts = self.model(input_ids, attention_mask)
        predicts = predicts.view(-1, predicts.size(-1))
        targets = targets.view(-1)
        return predicts, targets

    def loss_fn(self, predicts, targets):
        loss = F.cross_entropy(predicts, targets)
        return loss

    @torch.inference_mode()
    def infer(
        self,
        start_text,
        streaming=False,
        max_len=100,
        temperature=1.0,
        top_k=5
    ):
        self.model.eval()
        tokenizer = self.get_tokenizer(self.config.additional["tokenizer"])
        eos_id = tokenizer.eos_token_id
        token_ids = tokenizer.encode(start_text, add_special_tokens=False)
        token_ids.insert(0, eos_id)

        if streaming:
            print(start_text, end="", flush=True)

        for _ in range(max_len):
            input_ids = torch.tensor(
                token_ids[-max_len:],
                device=self.device
            ).unsqueeze(0)

            outputs = self.model(input_ids)
            logits = outputs[:, -1, :] / temperature
            top_k_logits, top_k_indices = torch.topk(logits, top_k)
            probabilities = torch.softmax(top_k_logits, dim=-1)
            next_token = top_k_indices[0, torch.multinomial(probabilities, 1)]
            next_token = next_token.item()

            token_ids.append(next_token)
            if next_token == eos_id:
                break
            if streaming:
                print(
                    tokenizer.decode([next_token], skip_special_tokens=True),
                    end="",
                    flush=True,
                )

        generated_text = tokenizer.decode(token_ids, skip_special_tokens=True)
        return generated_text


# For demonstration of a smaller dataset and faster training.
class CausalLanguageModelingNanoPipeline(CausalLanguageModelingPipeline):
    def get_dataset(self, test_stream=None):
        tokenizer = self.get_tokenizer(self.config.additional["tokenizer"])
        max_len = self.config.model.arch["max_len"]
        ds_train = load_dataset(
            "globis-university/aozorabunko-clean",
            split="train",
            streaming=True,
        )
        ds_test = load_dataset(
            "globis-university/aozorabunko-clean",
            split="train[:10]",
        )
        ds_train = TextDataset(ds_train, tokenizer, max_len)
        ds_test = TextDataset(ds_test, tokenizer, max_len)
        return ds_train, ds_test
