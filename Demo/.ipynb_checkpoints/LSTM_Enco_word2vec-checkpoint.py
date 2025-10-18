# ================================
# LSTM_Enco_word2vec.py
# ================================

import torch
import torch.nn as nn
from torch.nn.utils.rnn import pad_sequence
import pickle

# ================================
# MODEL CLASSES
# ================================

class LSTMCell(nn.Module):
    def __init__(self, input_size, hidden_size):
        super().__init__()
        self.hidden_size = hidden_size
        self.i2h = nn.Linear(input_size + hidden_size, 4 * hidden_size)
    
    def forward(self, input_t, hidden, cell):
        combined = torch.cat((input_t, hidden), dim=1)
        gates = self.i2h(combined)
        ingate, forgetgate, cellgate, outgate = gates.chunk(4, dim=1)
        ingate = torch.sigmoid(ingate)
        forgetgate = torch.sigmoid(forgetgate)
        cellgate = torch.tanh(cellgate)
        outgate = torch.sigmoid(outgate)
        cell = forgetgate * cell + ingate * cellgate
        hidden = outgate * torch.tanh(cell)
        return hidden, cell

class LSTM(nn.Module):
    def __init__(self, vocab_size, embedding_dim, hidden_dim, tagset_size, dropout_rate=0.3, embedding_matrix=None, pad_word_idx=0):
        super().__init__()
        self.hidden_dim = hidden_dim
        self.embedding = nn.Embedding(vocab_size, embedding_dim, padding_idx=pad_word_idx)
        if embedding_matrix is not None and embedding_matrix.shape == (vocab_size, embedding_dim):
            with torch.no_grad():
                self.embedding.weight.copy_(embedding_matrix)
        self.embedding.weight.requires_grad = False
        self.dropout = nn.Dropout(dropout_rate)
        self.lstm_cell = LSTMCell(embedding_dim, hidden_dim)
        self.hidden2tag = nn.Linear(hidden_dim, tagset_size)
    
    def forward(self, sentence, lengths):
        embeds = self.embedding(sentence)
        embeds = self.dropout(embeds)
        B, T, _ = embeds.size()
        device = embeds.device
        hidden = torch.zeros(B, self.hidden_dim, device=device)
        cell = torch.zeros(B, self.hidden_dim, device=device)
        outputs = []
        max_len = int(lengths.max().item())
        for t in range(max_len):
            mask = (t < lengths).float().unsqueeze(1)
            input_t = embeds[:, t, :]
            hidden_new, cell_new = self.lstm_cell(input_t, hidden, cell)
            hidden = hidden * (1 - mask) + hidden_new * mask
            cell = cell * (1 - mask) + cell_new * mask
            outputs.append(self.hidden2tag(hidden))
        if len(outputs) == 0:
            return torch.zeros(B, 0, self.hidden2tag.out_features, device=device)
        outputs = torch.stack(outputs, dim=1)
        return outputs

# ================================
# LOAD MODEL FUNCTION
# ================================

def load_model(model_path):
    """Load a trained LSTM model from pickle."""
    with open(model_path, 'rb') as f:
        checkpoint = pickle.load(f)
    
    word_to_ix = checkpoint['word_to_ix']
    tag_to_ix = checkpoint['tag_to_ix']
    vocab_size = checkpoint['vocab_size']
    tagset_size = checkpoint['tagset_size']
    embed_dim = checkpoint['embed_dim']
    hidden_dim = checkpoint['hidden_dim']
    embedding_matrix = checkpoint['embedding_matrix']
    
    model = LSTM(
        vocab_size=vocab_size,
        embedding_dim=embed_dim,
        hidden_dim=hidden_dim,
        tagset_size=tagset_size,
        dropout_rate=0.3,
        embedding_matrix=embedding_matrix,
        pad_word_idx=word_to_ix['<PAD>']
    )
    
    model.load_state_dict(checkpoint['model_state_dict'])
    model.eval()
    
    return model, word_to_ix, tag_to_ix

# ================================
# PREDICTION FUNCTION
# ================================

def predict_tags(model, sentences, word_to_ix, tag_to_ix):
    """
    Predict tags for a list of sentences.
    """
    device = torch.device('cpu')
    model.to(device)
    
    processed = []
    for sent in sentences:
        word_indices = [word_to_ix.get(w, word_to_ix['<UNK>']) for w in sent]
        processed.append(torch.tensor(word_indices, dtype=torch.long))
    
    lengths = torch.tensor([len(p) for p in processed], dtype=torch.long)
    padded = pad_sequence(processed, batch_first=True, padding_value=word_to_ix['<PAD>'])
    
    with torch.no_grad():
        outputs = model(padded, lengths)
        _, predicted = torch.max(outputs, 2)
    
    ix_to_tag = {v: k for k, v in tag_to_ix.items()}
    predicted_tags = []
    
    for i in range(len(sentences)):
        length = lengths[i].item()
        pred_tags = [ix_to_tag[int(predicted[i, j])] for j in range(length)]
        predicted_tags.append(pred_tags)
    
    return predicted_tags

# ================================
# OPTIONAL: Standalone test
# ================================

if __name__ == "__main__":
    print("LSTM_Enco_word2vec module loaded successfully.")
