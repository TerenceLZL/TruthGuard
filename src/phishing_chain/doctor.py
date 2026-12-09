import time
from pathlib import Path

from .common import runtime_info, select_device, synchronize, write_json


def doctor(name, output):
    import torch
    device = select_device(name)
    result = runtime_info()
    result["device"] = str(device)
    result["threads"] = torch.get_num_threads()
    if device.type == "npu":
        result["npu_name"] = torch.npu.get_device_name(device)
    model = torch.nn.Sequential(torch.nn.Linear(512, 256), torch.nn.ReLU(),
                                torch.nn.Linear(256, 1)).to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=1e-3)
    x = torch.randn(64, 512, device=device)
    y = torch.randint(0, 2, (64, 1), device=device).float()
    synchronize(device)
    begin = time.perf_counter()
    losses = []
    for _ in range(110):
        optimizer.zero_grad()
        loss = torch.nn.functional.binary_cross_entropy_with_logits(model(x), y)
        loss.backward()
        optimizer.step()
        losses.append(float(loss.detach().cpu()))
    synchronize(device)
    result.update(steps=110, elapsed_seconds=time.perf_counter() - begin,
                  first_loss=losses[0], final_loss=losses[-1], finite=all(__import__("math").isfinite(x) for x in losses))
    Path(output).parent.mkdir(parents=True, exist_ok=True)
    checkpoint = Path(output).with_suffix(".pt")
    torch.save(model.state_dict(), checkpoint)
    model.load_state_dict(torch.load(checkpoint, map_location=device, weights_only=True))
    result["checkpoint_roundtrip"] = True
    from .models import ChainClassifier
    chain = ChainClassifier().to(device)
    b = torch.randn(8, 384, device=device)
    e = torch.randn(8, 24, 770, device=device)
    seq = torch.tensor([[0, 1, -1]] * 8, device=device)
    chain(b, e, seq).sum().backward()
    synchronize(device)
    result["gru_forward_backward"] = True
    write_json(output, result)
    return result
