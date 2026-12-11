import torch


def cross_entropy(logits, targets):
    # logits: [..., vocab_size]
    # targets: [...]，每个位置是正确 token 的 ID
    # TODO 沿词表维减去最大值
    shifted=logits-logits.max(dim=-1, keepdim=True).values
    log_normalizer = shifted.exp().sum(dim=-1, keepdim=True).log()
    log_probs = shifted - log_normalizer
    # TODO 算 log(sum(exp(...)))，再用 gather 取正确 token 的分数
    # TODO 两者相减后取平均，返回一个标量 Tensor
    return -(log_probs.gather(dim=-1, index=targets.unsqueeze(-1)).squeeze(-1)).mean()


@torch.no_grad()
def clip_gradients(parameters, max_l2_norm):
    grads = [p.grad for p in parameters if p.grad is not None]
    if not grads:
        return

    # TODO 算所有梯度合起来的 L2 范数
    # TODO 超过上限时，用同一个系数对每个 grad 调用 mul_
    total_norm = torch.stack([g.norm() for g in grads]).norm()
    clip_coef = max_l2_norm / (total_norm + 1e-6)
    if clip_coef < 1:
        for g in grads:
            g.mul_(clip_coef)
