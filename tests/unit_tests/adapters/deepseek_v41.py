"""Non-thinking DeepSeek V4.1 chat examples shared by the SFT adapters."""

from tokenizers import Tokenizer
from tokenizers.models import WordLevel
from transformers import PreTrainedTokenizerFast


def chat_tokenizer():
    special = [
        "<｜begin▁of▁sentence｜>", "<｜end▁of▁sentence｜>", "<pad>", "<unk>",
        "<｜System｜>", "<｜User｜>", "<｜Assistant｜>", "</think>",
    ]
    vocab = {word: i for i, word in enumerate(special + ["system", "first", "one", "second", "two"])}
    backend = Tokenizer(WordLevel(vocab, unk_token="<unk>"))
    backend.add_special_tokens(special)
    return PreTrainedTokenizerFast(
        tokenizer_object=backend, bos_token=special[0], eos_token=special[1],
        pad_token=special[2], unk_token=special[3],
    )


def conversation(multiturn):
    messages = [{"role": "user", "content": "first"}, {"role": "assistant", "content": "one"}]
    ids = [0, 5, 9, 6, 7, 10, 1]
    if multiturn:
        messages.insert(0, {"role": "system", "content": "system"})
        messages.extend([{"role": "user", "content": "second"}, {"role": "assistant", "content": "two"}])
        ids[1:1] = [4, 8]
        ids.extend([5, 11, 6, 7, 12, 1])
    labels = [value if value in (10, 12, 1) else -100 for value in ids]
    return messages, ids, labels
