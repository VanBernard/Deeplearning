import random
import torch
from torch.utils.data import DataLoader, Dataset
from transformers import AutoTokenizer, AutoModelForCausalLM
from peft import LoraConfig, get_peft_model

class ReglaTresDataset(Dataset):
    """Genera ejemplos simples de regla de tres para entrenamiento."""
    def __init__(self, n_ejemplos, tokenizer):
        self.tokenizer = tokenizer
        self.datos = []
        for _ in range(n_ejemplos):
            a = random.randint(1, 20)
            b = random.randint(1, 20)
            c = random.randint(1, 20)
            x = b * c / a
            # Formulamos la pregunta en español
            prompt = f"Si {a} es a {b} como {c} es a"
            # Redondeamos a dos decimales para evitar secuencias largas
            respuesta = f" {x:.2f}"
            texto = prompt + respuesta
            tokens = tokenizer(texto, return_tensors="pt")
            tokens["labels"] = tokens["input_ids"].clone()
            self.datos.append(tokens)

    def __len__(self):
        return len(self.datos)

    def __getitem__(self, idx):
        ejemplo = {k: v.squeeze(0) for k, v in self.datos[idx].items()}
        return ejemplo


def main():
    modelo_base = "distilgpt2"  # modelo pequeño para el ejemplo
    tokenizer = AutoTokenizer.from_pretrained(modelo_base)
    tokenizer.pad_token = tokenizer.eos_token

    modelo = AutoModelForCausalLM.from_pretrained(modelo_base)

    # Configuración de LoRA
    configuracion_lora = LoraConfig(
        r=8,
        lora_alpha=16,
        target_modules=["c_attn", "c_proj"],
        lora_dropout=0.05,
        bias="none",
        task_type="CAUSAL_LM",
    )

    modelo = get_peft_model(modelo, configuracion_lora)

    # Dataset y dataloader
    dataset = ReglaTresDataset(n_ejemplos=50, tokenizer=tokenizer)
    dataloader = DataLoader(dataset, batch_size=4, shuffle=True)

    optim = torch.optim.AdamW(modelo.parameters(), lr=5e-4)
    modelo.train()
    for batch in dataloader:
        optim.zero_grad()
        batch = {k: v.to(modelo.device) for k, v in batch.items()}
        salida = modelo(**batch)
        salida.loss.backward()
        optim.step()
        # Solo un paso por lote, suficiente para demostrar el flujo
        break

    # Ejemplo de inferencia
    modelo.eval()
    prompt = "Si 2 es a 4 como 8 es a"
    tokens = tokenizer(prompt, return_tensors="pt").to(modelo.device)
    with torch.no_grad():
        generacion = modelo.generate(**tokens, max_new_tokens=4)
    print(tokenizer.decode(generacion[0]))


if __name__ == "__main__":
    main()
