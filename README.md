# Asistente Conversacional de Vestuario (Tema 2)

Prueba de concepto en Python de un asistente conversacional de vestuario que combina **LangGraph**, **LangChain + Ollama**, **RAG (ChromaDB)**, verificación de stock en **SQLite**, un clasificador de compatibilidad en **scikit-learn** y análisis de equidad con **Fairlearn**.

- **Diplomatura Universitaria en Inteligencia Artificial - Módulo 6**
- **Integrantes:** Juan Ignacio Sampedro, Clara Murillo y Juan Cruz Muñóz
- **Documentación del proyecto:**
  - Informe técnico completo (arquitectura, capturas de la interfaz, detalle de tests, análisis de resultados, limitaciones y conclusiones): **[INFORME.md](INFORME.md)**
  - Registro evolutivo de iteraciones y correcciones: **[CAMBIOS.md](CAMBIOS.md)**

---

## Requisitos y servicios

- **Python `3.12`** (`.python-version`) y dependencias fijadas en `requirements.txt`.
- **[Ollama](https://ollama.com/)** ejecutándose localmente en `http://localhost:11434`.
- Configuración por variables de entorno en `.env` (fuera del repositorio; plantilla en `.env.example`):
  - `OLLAMA_MODEL=qwen2.5:1.5b` (asistente liviano apto para 8 GB de RAM; configurable a `qwen2.5:3b` o `qwen2.5:latest`).
  - `OLLAMA_JUDGE_MODEL=qwen2.5:3b` (juez *LLM-as-a-judge* en `evaluacion.py`).

---

## Instalación desde una copia limpia

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
Copy-Item .env.example .env
```

> **Nota en Windows:** si PowerShell bloquea `Activate.ps1` (*Execution Policy*), ejecutar primero `Set-ExecutionPolicy -Scope Process -ExecutionPolicy Bypass` (o abrir una terminal `cmd` y usar `.venv\Scripts\activate.bat`). Si Windows Control de Aplicaciones bloquea ejecutables dentro de OneDrive, conviene clonar el repositorio en una ruta local (por ejemplo `C:\dev\outfit-agent-rag`) y usar `python -m pip`, `python -m streamlit` y `python -m pytest`.

Descargar los modelos en Ollama:

```powershell
ollama pull qwen2.5:1.5b
ollama pull qwen2.5:3b
```

Inicializar la base SQLite (`data/catalogo.db`), construir los índices vectoriales de ChromaDB (`data/chroma_db`) y entrenar el modelo de compatibilidad (`data/modelo_compatibilidad.joblib`):

```powershell
python init_db.py
```

---

## Uso de la interfaz (Streamlit)

```powershell
python -m streamlit run app.py
```

Abrir **`http://localhost:8501`** en el navegador. La interfaz incluye barra lateral con contexto retenido + 5 casos rápidos y 4 pestañas (**Chat**, **Recomendación Verificable**, **Ranking, Explicabilidad y Fairness** y **Estado { }**).

**Entradas sugeridas para probar el flujo:**
- **Caso exitoso (multi-turno con prenda propia y complemento):**
  1. *"Tengo una fiesta el sábado, ¿qué me recomendás?"* *(pide datos faltantes)*
  2. *"Casamiento de noche en verano, saco, M, 200"* *(recomienda `S-001`)*
  3. *"Te aclaro que ya tengo un pantalón negro y prefiero algo en verde oscuro."* *(cambia a `S-004`)*
  4. *"Bajé el presupuesto a 150, acepto otro color."* *(vuelve a `S-001`)*
  5. *"Subo el presupuesto a 210 y quiero llevar el saco y una camisa."* *(arma `S-001` + `C-001` = `$200 <= $210`)*
- **Caso problemático (stock agotado):** *"Tengo un casamiento de noche, busco el saco azul marino en talle L, mi presupuesto es 200."*
- **Caso problemático (evidencia insuficiente en RAG):** *"Necesito ropa para ir a esquiar a la nieve, soy talle M y tengo presupuesto de 500."*

---

## Validación y pruebas

```powershell
# 17 tests unitarios y de integracion (RAG, SQLite, ML, validaciones, concurrencia y flujos multi-turno)
pytest -v

# Comparacion de rankings (NDCG@3 / Kendall Tau), explicabilidad y fairness (20 escenarios)
python analisis_extension.py

# Benchmark de 14 casos (5 base + 9 multi-turno), metricas RAG y juez LLM
python evaluacion.py
```

**Resumen de resultados vigentes** (análisis completo en [INFORME.md](INFORME.md)):
- **Tests automáticos:** `17/17` aprobados (`pytest`).
- **Benchmark conversacional:** `14/14` aprobados en validación estructural y `100%` de acuerdo con el juez `qwen2.5:3b` (`Recall@3 = 1.00`, `MRR@3 = 0.9375`).
- **Extensión ML y Fairness:** `NDCG@3` sube de `0.6846` (RAG puro) a `0.9748` (ML + stock, `100%` top-1 viable); brecha de cobertura por talle `0.75` (`100%` en `S-M-L` vs. `25%` en `XL-XXL`).

---

## Estructura del repositorio

```text
.
├── init_db.py                  # Genera SQLite, indices ChromaDB y entrena el modelo ML
├── modelo_ml.py                # Dataset sintetico, LogisticRegression y explicabilidad
├── tools.py                    # Tools RAG (ChromaDB) con umbral 0.50 y consulta SQLite
├── agent.py                    # Grafo LangGraph, ToolNode, memoria y validador de salida
├── app.py                      # Interfaz web en Streamlit (4 pestanas + casos rapidos)
├── evaluacion.py               # Benchmark de 14 casos, metricas RAG y LLM-as-a-judge
├── analisis_extension.py       # Rankings (NDCG@3, Kendall Tau), explicabilidad y fairness
├── tests/test_sistema.py       # Suite de 17 tests automáticos con pytest
├── resultados_evaluacion.json  # Evidencias y trazas turno a turno del benchmark (14 casos)
├── resultados_extension.json   # Evidencias de rankings, explicabilidad y fairness
├── INFORME.md                  # Informe tecnico completo con capturas y conclusiones
├── docs/capturas/              # Capturas de la interfaz Streamlit recorriendo el Caso 9
├── CAMBIOS.md                  # Bitacora detallada de las 4 iteraciones
├── requirements.txt            # Dependencias con versiones fijadas (Python 3.12)
└── .env.example                # Plantilla de configuracion sin credenciales
```
