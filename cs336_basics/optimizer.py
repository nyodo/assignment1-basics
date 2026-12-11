import math
import torch


class AdamW(torch.optim.Optimizer):
    def __init__(
        self,
        params,
        lr=1e-3,
        betas=(0.9, 0.999),
        eps=1e-8,
        weight_decay=0.01,
    ):
        defaults = dict(lr=lr, betas=betas, eps=eps, weight_decay=weight_decay)
        super().__init__(params, defaults)

    @torch.no_grad()
    def step(self, closure=None):
        loss = None
        if closure is not None:
            with torch.enable_grad():
                loss = closure()

        for group in self.param_groups:
            lr = group["lr"]
            beta1, beta2 = group["betas"]
            eps = group["eps"]
            weight_decay = group["weight_decay"]

            for p in group["params"]:
                grad = p.grad
                if grad is None:
                    continue

                state = self.state[p]
                if not state:
                    state["t"] = 0
                    state["m"] = torch.zeros_like(p)
                    state["v"] = torch.zeros_like(p)

                # TODO 把 t 加一，用 grad 更新 m 和 v
                state["t"]+=1
                state["m"]= beta1*state["m"]+(1-beta1)*grad
                state["v"]= beta2*state["v"]+(1-beta2)*grad.pow(2)
                # TODO 用 math.sqrt 等操作算偏差修正后的 lr_t
                p.mul_(1-lr*weight_decay)
                lr_t = lr*math.sqrt(1-beta2**state["t"])/(1-beta1**state["t"])
                # TODO 把更新后的 t、m、v 保存回 state
                update = state["m"]/(state["v"].sqrt()+eps)
                p.add_(update, alpha=-lr_t)

        return loss


def get_lr_cosine_schedule(
    it,
    max_learning_rate,
    min_learning_rate,
    warmup_iters,
    cosine_cycle_iters,
):
    # TODO it < warmup_iters 时，返回线性升温的 LR
    # TODO it >= cosine_cycle_iters 时，返回 min_learning_rate
    # TODO 中间用 math.cos 算余弦衰减
    if it<warmup_iters:
        return max_learning_rate*it/warmup_iters
    elif it>=cosine_cycle_iters:
        return min_learning_rate
    else:
        progress = (it-warmup_iters)/(cosine_cycle_iters-warmup_iters)
        cosine_decay = 0.5*(1+math.cos(math.pi*progress))
        return min_learning_rate+(max_learning_rate-min_learning_rate)*cosine_decay
    raise NotImplementedError
