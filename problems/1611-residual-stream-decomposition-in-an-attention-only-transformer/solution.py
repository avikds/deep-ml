import numpy as np


def attn_only_forward(tokens, W):
    """Return final residual and per-component writes."""

    tokens = np.asarray(tokens, dtype=int)
    T = len(tokens)

    W_E = W["W_E"]
    W_pos = W["W_pos"]
    W_U = W["W_U"]

    # Initial embedding residual
    residual = W_E[tokens] + W_pos[:T]
    writes = {"embed": residual.copy()}

    for layer_idx, layer in enumerate(W["layers"]):
        # All heads read the same layer-input residual
        layer_input = residual.copy()
        head_outputs = []

        for head_idx, head in enumerate(layer):
            Q = layer_input @ head["W_Q"]
            K = layer_input @ head["W_K"]
            V = layer_input @ head["W_V"]

            dh = Q.shape[-1]

            # Scaled dot-product attention
            scores = Q @ K.T / np.sqrt(dh)

            # Causal mask
            mask = np.triu(
                np.ones((T, T), dtype=bool),
                k=1
            )
            scores = np.where(mask, -1e9, scores)

            # Stable softmax
            scores -= scores.max(axis=-1, keepdims=True)
            attention = np.exp(scores)
            attention /= attention.sum(axis=-1, keepdims=True)

            # Head output
            z = attention @ V
            output = z @ head["W_O"]

            writes[("head", layer_idx, head_idx)] = output.copy()
            head_outputs.append(output)

        # Residual additions happen after all heads
        if head_outputs:
            residual = layer_input + np.sum(head_outputs, axis=0)

    return residual, writes


def direct_logit_attribution(writes, W_U, tok_a, tok_b, pos=-1):
    """Calculate each component's contribution to the logit difference."""

    W_U = np.asarray(W_U)

    # Unembedding direction for the logit difference
    direction = W_U[:, tok_a] - W_U[:, tok_b]

    contributions = {}

    for key, write in writes.items():
        contribution = np.asarray(write)[pos] @ direction
        contributions[key] = round(float(contribution), 6)

    return contributions