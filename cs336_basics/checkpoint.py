import torch


def save_checkpoint(model, optimizer, iteration, out):
    # TODO 建一个字典，存 model.state_dict()、
    # optimizer.state_dict() 和 iteration
    # TODO 用 torch.save 把字典写到 out
    checkpoint = {
        "model": model.state_dict(),
        "optimizer": optimizer.state_dict(),
        "iteration": iteration,
    }
    torch.save(checkpoint, out)


def load_checkpoint(src, model, optimizer):
    checkpoint = torch.load(src, map_location="cpu")
    # TODO 用 load_state_dict 恢复 model 和 optimizer
    # TODO 返回存下来的 iteration
    model.load_state_dict(checkpoint["model"])
    optimizer.load_state_dict(checkpoint["optimizer"])
    return checkpoint["iteration"]
