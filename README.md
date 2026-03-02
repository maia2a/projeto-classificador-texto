
---

# Text Classifier API

Classificador de texto para análise de sentimentos ou detecção de spam, implementado com **Machine Learning clássico** e exposto via **API REST** com FastAPI.

## 🧩 Funcionalidades

- Classificação de texto em categorias como:
  - Positivo / Negativo
  - Spam / Ham
- API REST leve e rápida com suporte à inferência via JSON.
- Arquitetura limpa e modular, com separação de responsabilidades.
- Treinamento de modelo usando Scikit-Learn e serialização com Joblib.

## 🛠️ Tecnologias

-.9+**
- **Pandas**: Manipulação de dados
- **Scikit-Learn**: Treinamento e avaliação de modelos
- **FastAPI**: Criação da API REST
- **Uvicorn**: Servidor ASGI
- **Joblib**: Persistência do modelo

## 📦 Estrutura de Pastas

```
projeto-classificador-texto/
│
├── src/
│   ├── models/
│   │   ├── train_model.py      # Treina e salva modelo
│   │   └── load_model.py       # Carrega modelo
│   ├── api/
│   │   └── main.py             # Rota da API
│   └── data/
│       └── preprocess.py       # Pré-processamento de texto
│
├── models/
│   └── model.pkl               # Modelo treinado
├── tests/
├── requirements.txt
└── README.md
```

## 🚀 Como Executar

### 1. Clonar o repositório

```bash
git clone <url-do-repositorio>
cd projeto-classificador-texto
```

### 2. Criar ambiente virtual

```bash
python -m venv venv
source venv/bin/activate.fish  # ou activate (bash/zsh)
```

### 3. Instalar dependências

```bash
pip install -r requirements.txt
```

### 4. Treinar o modelo

```bash
python src/models/train_model.py
```

### 5. Rodar a API

```bash
uvicorn src.api.main:app --reload
```

Acesse a documentação interativa em: [http://localhost:8000/docs](http://localhost:8000/docs)

## 🌐 Rotas Disponíveis

- `POST /predict`
  - Requisição:
    ```json
    {
      "text": "This is an amazing product!"
    }
    ```
  - Resposta:
    ```json
    {
      "prediction": "positive"
    }
    ```

## ✅ Boas Práticas Aplicadas

- Arquitetura limpa (Clean Architecture)
- Tipagem estática com Pydantic
- Separação de camadas (dados, modelo, API)
- Código limpo e documentado

## 📈 Futuras Melhorias

- Adicionar suiplas classes (multilabel).
- Incluir pipeline de validação contínua (CI).
- Deploy automatizado em nuvem (Render, Heroku).

---
