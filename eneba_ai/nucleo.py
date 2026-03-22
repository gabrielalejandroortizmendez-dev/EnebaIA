import torch
import torch.nn as nn
import json
import os

def chat():
    print("Iniciando Eneba AI...")
    
    # Rutas asumiendo que el usuario ya monto su Google Drive en Colab
    ruta_vocabulario = '/content/drive/MyDrive/Eneba_AI/vocabulario.json'
    ruta_modelo = '/content/drive/MyDrive/Eneba_AI/modelo_wiki_final.pth'
    
    if not os.path.exists(ruta_modelo):
        print("Error: No se encontro el cerebro en Google Drive. Asegurate de conectar el Drive primero.")
        return

    with open(ruta_vocabulario, 'r') as f:
        caracteres = json.load(f)

    vocab_size = len(caracteres)
    char_to_ix = {ch: i for i, ch in enumerate(caracteres)}
    ix_to_char = {i: ch for i, ch in enumerate(caracteres)}
    seq_length = 20

    class BloqueResidual(nn.Module):
        def __init__(self, hidden_dim):
            super(BloqueResidual, self).__init__()
            self.lineal = nn.Linear(hidden_dim, hidden_dim)
            self.relu = nn.ReLU()
            self.norm = nn.LayerNorm(hidden_dim)
        def forward(self, x):
            return x + self.relu(self.norm(self.lineal(x)))

    class MegaCerebro(nn.Module):
        def __init__(self, vocab_size, embedding_dim, hidden_dim, num_layers):
            super(MegaCerebro, self).__init__()
            self.embeddings = nn.Embedding(vocab_size, embedding_dim)
            self.entrada = nn.Linear(seq_length * embedding_dim, hidden_dim)
            self.capas = nn.ModuleList([BloqueResidual(hidden_dim) for _ in range(num_layers)])
            self.salida = nn.Linear(hidden_dim, vocab_size)
        def forward(self, inputs):
            x = self.embeddings(inputs).view((inputs.shape[0], -1))
            x = self.entrada(x)
            for capa in self.capas:
                x = capa(x)
            return self.salida(x)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    modelo = MegaCerebro(vocab_size, embedding_dim=64, hidden_dim=128, num_layers=128).to(device)
    modelo.load_state_dict(torch.load(ruta_modelo, map_location=device))
    modelo.eval()

    print("\n--- ENEBA AI LISTA PARA HABLAR ---")
    while True:
        inicio = input("\nTu entrada: ").lower()
        if inicio == 'salir':
            break
        if len(inicio) < seq_length:
            print(f"Escribe al menos {seq_length} caracteres.")
            continue

        texto_generado = inicio
        for _ in range(100): 
            contexto = texto_generado[-seq_length:]
            context_idxs = torch.tensor([char_to_ix[c] for c in contexto], dtype=torch.long).unsqueeze(0).to(device)
            with torch.no_grad():
                logits = modelo(context_idxs)
                pred_idx = torch.argmax(logits, dim=1).item()
                texto_generado += ix_to_char[pred_idx]
        print(f"Eneba responde:\n{texto_generado}")
  
