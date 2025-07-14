from train.reverse_mode import ReverseMode


class ForwardMode(ReverseMode):
    def __init__(self):
        super().__init__(enabled=False)