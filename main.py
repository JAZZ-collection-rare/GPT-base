
import math
import random

random.seed(42)


# ==========================================
# 1. automatic differentiation
# ==========================================

class Value:
    def __init__(self, data, children=()):
        self.data = float(data)
        self.grad = 0.0
        self._prev = set(children)
        self._backward = lambda: None

    def __add__(self, other):
        other = other if isinstance(other, Value) else Value(other)
        out = Value(self.data + other.data, (self, other))

        def backward():
            self.grad += out.grad
            other.grad += out.grad

        out._backward = backward
        return out

    def __radd__(self, other):
        return self + other

    def __neg__(self):
        return self * -1

    def __sub__(self, other):
        other = other if isinstance(other, Value) else Value(other)
        return self + (-other)

    def __rsub__(self, other):
        return Value(other) - self

    def __mul__(self, other):
        other = other if isinstance(other, Value) else Value(other)
        out = Value(self.data * other.data, (self, other))

        def backward():
            self.grad += other.data * out.grad
            other.grad += self.data * out.grad

        out._backward = backward
        return out

    def __rmul__(self, other):
        return self * other

    def __truediv__(self, other):
        other = other if isinstance(other, Value) else Value(other)
        return self * (other ** -1)

    def __pow__(self, power):
        out = Value(self.data ** power, (self,))

        def backward():
            self.grad += power * self.data ** (power - 1) * out.grad

        out._backward = backward
        return out

    def exp(self):
        out = Value(math.exp(self.data), (self,))

        def backward():
            self.grad += out.data * out.grad

        out._backward = backward
        return out

    def log(self):
        out = Value(math.log(self.data), (self,))

        def backward():
            self.grad += (1 / self.data) * out.grad

        out._backward = backward
        return out

    def relu(self):
        out = Value(max(0, self.data), (self,))

        def backward():
            self.grad += (1 if self.data > 0 else 0) * out.grad

        out._backward = backward
        return out

    def backward(self):
        topo = []
        visited = set()

        def build(node):
            if node not in visited:
                visited.add(node)

                for child in node._prev:
                    build(child)

                topo.append(node)

        build(self)

        self.grad = 1.0

        for node in reversed(topo):
            node._backward()


# ==========================================
# 2. mathematical functions
# ==========================================

def create_matrix(rows, cols, scale=0.1):
    return [
        [Value(random.uniform(-scale, scale)) for _ in range(cols)]
        for _ in range(rows)
    ]


def create_vector(size, value=0.0):
    return [Value(value) for _ in range(size)]


def linear(x, weights, bias):
    result = []

    for i in range(len(weights)):
        total = bias[i]

        for j in range(len(x)):
            total += x[j] * weights[i][j]

        result.append(total)

    return result


def linear_no_bias(x, weights):
    result = []

    for i in range(len(weights)):
        total = Value(0)

        for j in range(len(x)):
            total += x[j] * weights[i][j]

        result.append(total)

    return result


def softmax(values):
    max_value = max(v.data for v in values)

    exp_values = [
        (v - max_value).exp()
        for v in values
    ]

    total = sum(exp_values)

    return [v / total for v in exp_values]


def layer_norm(x, gamma, beta, eps=1e-5):
    mean = sum(x) / len(x)

    variance = sum(
        (v - mean) ** 2 for v in x
    ) / len(x)

    normalized = [
        (v - mean) / (variance + eps) ** 0.5
        for v in x
    ]

    return [
        normalized[i] * gamma[i] + beta[i]
        for i in range(len(x))
    ]


# ==========================================
# 3. Mini GPT
# ==========================================

class MiniGPT:

    def __init__(
        self,
        vocab_size,
        d_model=4,
        num_heads=2,
        max_seq_len=4,
        ff_size=8
    ):

        assert d_model % num_heads == 0

        self.vocab_size = vocab_size
        self.d_model = d_model
        self.num_heads = num_heads
        self.head_size = d_model // num_heads
        self.max_seq_len = max_seq_len

        # Token and positional embeddings
        self.token_embedding = create_matrix(
            vocab_size, d_model
        )

        self.position_embedding = create_matrix(
            max_seq_len, d_model
        )

        # Independent Q, K, V weights for each head
        self.WQ = [
            create_matrix(self.head_size, d_model)
            for _ in range(num_heads)
        ]

        self.WK = [
            create_matrix(self.head_size, d_model)
            for _ in range(num_heads)
        ]

        self.WV = [
            create_matrix(self.head_size, d_model)
            for _ in range(num_heads)
        ]

        # Attention output projection
        self.WO = create_matrix(d_model, d_model)
        self.bO = create_vector(d_model)

        # First LayerNorm
        self.ln1_gamma = create_vector(d_model, 1)
        self.ln1_beta = create_vector(d_model, 0)

        # Feed Forward Network
        self.W1 = create_matrix(ff_size, d_model)
        self.b1 = create_vector(ff_size)

        self.W2 = create_matrix(d_model, ff_size)
        self.b2 = create_vector(d_model)

        # Second LayerNorm
        self.ln2_gamma = create_vector(d_model, 1)
        self.ln2_beta = create_vector(d_model, 0)

        # Final LayerNorm
        self.lnf_gamma = create_vector(d_model, 1)
        self.lnf_beta = create_vector(d_model, 0)

        # Vocabulary projection
        self.W_vocab = create_matrix(vocab_size, d_model)
        self.b_vocab = create_vector(vocab_size)

        self.parameters = []
        self.collect_parameters()

    def collect_nested(self, item):
        if isinstance(item, Value):
            self.parameters.append(item)

        elif isinstance(item, list):
            for element in item:
                self.collect_nested(element)

    def collect_parameters(self):
        self.parameters = []

        groups = [
            self.token_embedding,
            self.position_embedding,
            self.WQ,
            self.WK,
            self.WV,
            self.WO,
            self.W1,
            self.W2,
            self.W_vocab,
            self.bO,
            self.b1,
            self.b2,
            self.b_vocab,
            self.ln1_gamma,
            self.ln1_beta,
            self.ln2_gamma,
            self.ln2_beta,
            self.lnf_gamma,
            self.lnf_beta
        ]

        for group in groups:
            self.collect_nested(group)

    # ======================================
    # Forward
    # ======================================

    def forward(self, token_ids):

        seq_len = len(token_ids)

        if seq_len > self.max_seq_len:
            raise ValueError("Sequence is too long")

        # Token Embedding + Position Embedding
        x = []

        for position, token_id in enumerate(token_ids):

            row = []

            for j in range(self.d_model):

                value = (
                    self.token_embedding[token_id][j]
                    + self.position_embedding[position][j]
                )

                row.append(value)

            x.append(row)

        # LayerNorm before Attention
        norm_x = [
            layer_norm(row, self.ln1_gamma, self.ln1_beta)
            for row in x
        ]

        # Multi-Head Causal Attention
        head_outputs = []

        for head in range(self.num_heads):

            Q = [
                linear_no_bias(row, self.WQ[head])
                for row in norm_x
            ]

            K = [
                linear_no_bias(row, self.WK[head])
                for row in norm_x
            ]

            V = [
                linear_no_bias(row, self.WV[head])
                for row in norm_x
            ]

            head_result = []

            for i in range(seq_len):

                scores = []

                # Causal Mask
                for j in range(i + 1):

                    score = sum(
                        Q[i][k] * K[j][k]
                        for k in range(self.head_size)
                    )

                    score = score / math.sqrt(self.head_size)

                    scores.append(score)

                weights = softmax(scores)

                output_row = []

                for k in range(self.head_size):

                    value = sum(
                        weights[j] * V[j][k]
                        for j in range(i + 1)
                    )

                    output_row.append(value)

                head_result.append(output_row)

            head_outputs.append(head_result)

        # Concatenate Heads
        attention_rows = []

        for position in range(seq_len):

            combined = []

            for head in range(self.num_heads):
                combined.extend(head_outputs[head][position])

            projected = linear(
                combined,
                self.WO,
                self.bO
            )

            attention_rows.append(projected)

        # First Residual Connection
        x = [
            [
                x[i][j] + attention_rows[i][j]
                for j in range(self.d_model)
            ]
            for i in range(seq_len)
        ]

        # Feed Forward Network
        ffn_outputs = []

        for row in x:

            normalized = layer_norm(
                row,
                self.ln2_gamma,
                self.ln2_beta
            )

            hidden = linear(
                normalized,
                self.W1,
                self.b1
            )

            hidden = [
                value.relu()
                for value in hidden
            ]

            result = linear(
                hidden,
                self.W2,
                self.b2
            )

            ffn_outputs.append(result)

        # Second Residual Connection
        x = [
            [
                x[i][j] + ffn_outputs[i][j]
                for j in range(self.d_model)
            ]
            for i in range(seq_len)
        ]

        # Final LayerNorm + Vocabulary Projection
        logits = []

        for row in x:

            normalized = layer_norm(
                row,
                self.lnf_gamma,
                self.lnf_beta
            )

            result = linear(
                normalized,
                self.W_vocab,
                self.b_vocab
            )

            logits.append(result)

        return logits


# ==========================================
# 4. dataset and tokenizer
# ==========================================

sentences = [
    ["i", "am", "mohsen"],
    ["i", "am", "norozi"],
    ["you", "like", "python"],
    ["you", "like", "coding"]
]

special_tokens = ["<BOS>", "<EOS>"]

all_words = set(special_tokens)

for sentence in sentences:
    all_words.update(sentence)

vocabulary = {
    word: index
    for index, word in enumerate(sorted(all_words))
}

reverse_vocabulary = {
    index: word
    for word, index in vocabulary.items()
}

# Prepare next-token training examples
training_data = []

for sentence in sentences:

    full_sequence = (
        ["<BOS>"] + sentence + ["<EOS>"]
    )

    ids = [
        vocabulary[word]
        for word in full_sequence
    ]

    inputs = ids[:-1]
    targets = ids[1:]

    training_data.append((inputs, targets))


# ==========================================
# 5. Cross Entropy Loss
# ==========================================

def sequence_loss(logits, targets):

    losses = []

    for position in range(len(targets)):

        probabilities = softmax(logits[position])

        target_probability = probabilities[
            targets[position]
        ]

        loss = -target_probability.log()

        losses.append(loss)

    return sum(losses) / len(losses)


# ==========================================
# 6. Initialize Model
# ==========================================

model = MiniGPT(
    vocab_size=len(vocabulary),
    d_model=4,
    num_heads=2,
    max_seq_len=4,
    ff_size=8
)

learning_rate = 0.03
epochs = 30

print("Vocabulary:", vocabulary)
print("Parameters:", len(model.parameters))


# ==========================================
# 7. Training Loop
# ==========================================

for epoch in range(epochs):

    random.shuffle(training_data)

    total_loss = 0

    for inputs, targets in training_data:

        # Forward Pass
        logits = model.forward(inputs)

        # Calculate Loss
        loss = sequence_loss(logits, targets)

        # Clear Gradients
        for parameter in model.parameters:
            parameter.grad = 0.0

        # Backpropagation
        loss.backward()

        # Gradient Descent
        for parameter in model.parameters:

            parameter.data -= (
                learning_rate * parameter.grad
            )

        total_loss += loss.data

    average_loss = total_loss / len(training_data)

    if epoch % 5 == 0 or epoch == epochs - 1:

        print(
            f"Epoch {epoch:3d} | Loss: {average_loss:.4f}"
        )


# ==========================================
# 8. Text Generation
# ==========================================

def generate(model, prompt, max_new_tokens=3):

    tokens = ["<BOS>"] + prompt.split()

    for _ in range(max_new_tokens):

        context = tokens[-model.max_seq_len:]

        input_ids = [
            vocabulary[token]
            for token in context
        ]

        logits = model.forward(input_ids)

        # Predict from the last position
        probabilities = softmax(logits[-1])

        next_id = max(
            range(len(probabilities)),
            key=lambda i: probabilities[i].data
        )

        next_token = reverse_vocabulary[next_id]

        if next_token == "<EOS>":
            break

        tokens.append(next_token)

    return " ".join(tokens[1:])


# ==========================================
# 9. test Generation
# ==========================================
prompt = input("\nprompt: ").lower().strip()

result = generate(model, prompt)

print("Generated:", " ".join(result))