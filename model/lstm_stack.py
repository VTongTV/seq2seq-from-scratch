import torch
import torch.nn as nn

from model.lstm_cell import LSTMCell


def zero_state(num_layers, batch_size, hidden_size, device=None):
    h = torch.zeros(num_layers, batch_size, hidden_size, device=device)
    c = torch.zeros(num_layers, batch_size, hidden_size, device=device)
    return h, c


class LSTMStack(nn.Module):
    def __init__(self, input_size, hidden_size, num_layers):
        super().__init__()
        self.input_size = input_size
        self.hidden_size = hidden_size
        self.num_layers = num_layers
        self.layers = nn.ModuleList()
        for layer in range(num_layers):
            layer_input = input_size if layer == 0 else hidden_size
            self.layers.append(LSTMCell(layer_input, hidden_size))

    def init_state(self, batch_size):
        device = next(self.parameters()).device
        return zero_state(self.num_layers, batch_size, self.hidden_size, device)

    def forward(self, x, state=None):
        seq_len, batch_size, _ = x.shape
        if state is None:
            state = self.init_state(batch_size)
        h, c = state
        h_list = [h[layer] for layer in range(self.num_layers)]
        c_list = [c[layer] for layer in range(self.num_layers)]
        outputs = []
        for t in range(seq_len):
            layer_input = x[t]
            for layer in range(self.num_layers):
                layer_input, c_list[layer] = self.layers[layer](
                    layer_input, (h_list[layer], c_list[layer])
                )
                h_list[layer] = layer_input
            outputs.append(layer_input)
        output = torch.stack(outputs, dim=0)
        h = torch.stack(h_list, dim=0)
        c = torch.stack(c_list, dim=0)
        return output, (h, c)