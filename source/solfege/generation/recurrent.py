"""RWKV-7 recurrent inference."""
from pathlib import Path

class RecurrentRWKV:
    def __init__(self, checkpoint: Path, device=None):
        import torch

        self.torch = torch
        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        if self.device == "cpu":
            torch.set_num_threads(min(4, torch.get_num_threads()))
        payload = torch.load(checkpoint, map_location="cpu", weights_only=True, mmap=True)
        config = payload["config"]["model"]
        self.layers, self.width = config["layers"], config["width"]
        self.context = config["context"]
        self.heads = self.width // 64
        self.weights = {
            name: value.to(device=self.device, dtype=torch.float32).squeeze()
            for name, value in payload["model"].items()
        }
        self.reset()
        self.graph = None
        if self.device == "cuda":
            self.input_token = torch.zeros(1, dtype=torch.long, device=self.device)
            warmup = torch.cuda.Stream()
            warmup.wait_stream(torch.cuda.current_stream())
            with torch.cuda.stream(warmup), torch.inference_mode():
                for _ in range(3):
                    self._step(self.input_token)
            torch.cuda.current_stream().wait_stream(warmup)
            self.reset()
            self.graph = torch.cuda.CUDAGraph()
            with torch.inference_mode(), torch.cuda.graph(self.graph):
                self.output = self._step(self.input_token)
            self.reset()

    def reset(self):
        torch = self.torch
        if hasattr(self, "states"):
            self.att_previous.zero_()
            self.ffn_previous.zero_()
            self.states.zero_()
        else:
            self.att_previous = torch.zeros(self.layers, self.width, device=self.device)
            self.ffn_previous = torch.zeros_like(self.att_previous)
            self.states = torch.zeros(self.layers, self.heads, 64, 64, device=self.device)

    def step(self, token: int):
        if self.graph is not None:
            self.input_token.fill_(token)
            self.graph.replay()
            return self.output
        return self._step(token)

    def _step(self, token):
        torch, weights = self.torch, self.weights
        F = torch.nn.functional

        def norm(x, name):
            return F.layer_norm(x, (self.width,), weights[name + ".weight"], weights[name + ".bias"])

        x = weights["emb.weight"][token].reshape(self.width)
        x = norm(x, "blocks.0.ln0")
        first_value = None
        for layer in range(self.layers):
            block = f"blocks.{layer}."
            att = block + "att."
            ainput = norm(x, block + "ln1")
            delta = self.att_previous[layer] - ainput
            mixed = {key: ainput + delta * weights[att + "x_" + key] for key in "rwkvag"}
            self.att_previous[layer] = ainput
            r = F.linear(mixed["r"], weights[att + "receptance.weight"])
            w = weights[att + "w0"] + torch.tanh(mixed["w"] @ weights[att + "w1"]) @ weights[att + "w2"]
            k = F.linear(mixed["k"], weights[att + "key.weight"])
            v = F.linear(mixed["v"], weights[att + "value.weight"])
            if layer == 0:
                first_value = v
            else:
                blend = torch.sigmoid(weights[att + "v0"] + (mixed["v"] @ weights[att + "v1"]) @ weights[att + "v2"])
                v = v + (first_value - v) * blend
            a = torch.sigmoid(weights[att + "a0"] + (mixed["a"] @ weights[att + "a1"]) @ weights[att + "a2"])
            g = torch.sigmoid(mixed["g"] @ weights[att + "g1"]) @ weights[att + "g2"]
            kk = F.normalize((k * weights[att + "k_k"]).view(self.heads, 64), dim=-1)
            k = (k * (1 + (a - 1) * weights[att + "k_a"])).view(self.heads, 64)
            r, v = r.view(self.heads, 64), v.view(self.heads, 64)
            decay = torch.exp(-0.6065306597 * torch.sigmoid(w)).view(self.heads, 64)
            state = self.states[layer]
            correction = torch.matmul(state, -kk.unsqueeze(-1))
            state = state * decay.unsqueeze(-2) + correction * (kk * a.view(self.heads, 64)).unsqueeze(-2) + v.unsqueeze(-1) * k.unsqueeze(-2)
            self.states[layer] = state
            y = torch.matmul(state, r.unsqueeze(-1)).flatten()
            y = F.group_norm(y.view(1, self.width, 1), self.heads, weights[att + "ln_x.weight"], weights[att + "ln_x.bias"], eps=64e-5).flatten()
            y = y + ((r * k * weights[att + "r_k"]).sum(-1, keepdim=True) * v).flatten()
            x = x + F.linear(y * g, weights[att + "output.weight"])
            finput = norm(x, block + "ln2")
            fmixed = finput + (self.ffn_previous[layer] - finput) * weights[block + "ffn.x_k"]
            self.ffn_previous[layer] = finput
            hidden = F.relu(F.linear(fmixed, weights[block + "ffn.key.weight"])).square()
            x = x + F.linear(hidden, weights[block + "ffn.value.weight"])
        return F.linear(norm(x, "ln_out"), weights["head.weight"])
