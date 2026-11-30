import torch
from thop import profile
def get_model(cfg, device, **kwargs):
    from model.TSDFMamba import TSDFMamba as fun_model
    model = fun_model(input_dim=cfg.model['bands'], num_classes=cfg.model['num_classes'],
                      hidden_dim=32, blocks=3).to(device)

    return model

if __name__ == "__main__":
    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    from model.TSDFMamba import TSDFMamba as fun_model
    model =  fun_model(input_dim=155, num_classes=2,
                      hidden_dim=32, blocks=3).to(device)

    model.eval()
    B=1
    C=155
    H,W = 450, 140
    x1 = torch.randn(B,C,H,W, device=device)
    x2 = torch.randn(B,C,H,W, device=device)

    # 参数量统计
    total_params = sum(p.numel() for p in model.parameters())
    trainable_params = sum(
        p.numel() for p in model.parameters() if p.requires_grad
    )

    print(f"Total Params: {total_params / 1e6:.4f} M")
    print(f"Trainable Params: {trainable_params / 1e6:.4f} M")

    # 计算量统计
    if profile is not None:
        macs, thop_params = profile(
            model,
            inputs=(x1, x2),
            verbose=False
        )

        print(f"MACs: {macs / 1e9:.4f} G")
        print(f"FLOPs: {2 * macs / 1e9:.4f} G")
        print(f"THOP Params: {thop_params / 1e6:.4f} M")

