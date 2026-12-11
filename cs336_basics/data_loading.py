import numpy as np
import torch


def get_batch(dataset, batch_size, context_length, device):
    starts = np.random.randint(
        0, len(dataset) - context_length, size=batch_size
    )

    x = np.empty((batch_size, context_length), dtype=dataset.dtype)
    y = np.empty_like(x)

    for row, start in enumerate(starts):
        # TODO 从 start 开始取 context_length + 1 个 token
        window = dataset[start:start + context_length + 1]
        # TODO 把窗口前 T 项填进 x[row]，后 T 项填进 y[row]
        x[row] = window[:-1]
        y[row] = window[1:]

    return (
        torch.as_tensor(x, dtype=torch.long, device=device),
        torch.as_tensor(y, dtype=torch.long, device=device),
    )
