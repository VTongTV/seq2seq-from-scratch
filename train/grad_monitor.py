class GradMonitor:
    def __init__(self):
        self.values = []

    def record(self, model):
        total = 0.0
        count = 0
        for param in model.parameters():
            if param.grad is not None:
                total += param.grad.norm().item()
                count += 1
        mean = total / count if count else 0.0
        self.values.append(mean)
        return mean

    def report(self):
        if not self.values:
            return "no gradient values"
        peak = max(self.values)
        last = self.values[-1]
        return f"grad mean {last:.4f} peak {peak:.4f} over {len(self.values)} steps"