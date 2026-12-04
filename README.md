# Asistente Conversacional de Vestuario (Tema 2)

Trabajo Práctico Grupal - Módulo 6 (Diplomatura Universitaria en Inteligencia Artificial)  
**Integrantes:** Juan Ignacio Sampedro, Clara Murillo y Juan Cruz Muñóz.

## 1. Problema, Usuarios y Alcance

El proyecto implementa y evalúa una prueba de concepto en Python para asistir a personas que necesitan armar un conjunto de ropa para un evento social o laboral (casamientos de noche o de día, cócteles, graduaciones, cenas formales o cumpleaños), combinando prendas que ya tienen en su guardarropa con productos disponibles en el catálogo de una tienda.

- **Usuarios destinatarios:** clientes de una tienda de indumentaria que buscan recomendaciones rápidas sin revisar todo el catálogo manualmente y necesitan certezas sobre talle, stock real y presupuesto total.
- **Alcance funcional:**
  1. Extracción y retención de preferencias y restricciones en múltiples turnos (evento, estación, prenda buscada, talle, presupuesto, color y prendas propias).
  2. Recuperación semántica (RAG) sobre guías de estilo identificadas (`GUIA-01` a `GUIA-08`) y fichas descriptivas de productos, con control de umbral para detectar consultas sin evidencia suficiente.
  3. Verificación estructurada en SQLite de talle, unidades en stock y precio, con diagnóstico automático de la restricción bloqueante cuando ninguna combinación es viable.
  4. Ordenamiento de candidatos mediante un modelo supervisado de Machine Learning (`LogisticRegression`), explicabilidad global/local de sus variables y análisis de equidad (*fairness*) por grupo de talle.

El detalle de los errores corregidos respecto de la primera iteración del repositorio se documenta en [CAMBIOS.md](CAMBIOS.md).

## 2. Arquitectura y Rol de cada Framework

Siguiendo los criterios de diseño vistos en el curso sobre la escala de agencia, se optó por un **workflow con estado y aristas condicionales en LangGraph** en lugar de un loop ReAct abierto o de `DeepAgents`:

- **LangGraph:** orquesta el grafo de estados (`State`), controla las bifurcaciones deterministas (datos faltantes, falta de evidencia, verificación de stock y generación) y mantiene la memoria conversacional entre turnos mediante `InMemorySaver` (`thread_id`).
- **LangChain + Ollama (`langchain-ollama`):** conecta el LLM local (`qwen2.5:latest` por defecto, configurable por `.env` a variantes más livianas como `qwen2.5:1.5b` o `qwen2.5:3b`) para extracción estructurada (`with_structured_output` con Pydantic), redacción fundamentada de respuestas y evaluación *LLM-as-a-judge*.
- **ChromaDB + HuggingFace (`all-MiniLM-L6-v2`):** almacena y recupera por similitud coseno dos colecciones separadas (`guias_estilo` y `fichas_productos`).
- **SQLite (`sqlite3`):** fuente relacional estructurada (`data/catalogo.db`) que resuelve la consulta exacta de stock, talles y precios sobre 58 variantes de inventario.
- **scikit-learn + Fairlearn:** entrenamiento y evaluación del clasificador de compatibilidad (`LogisticRegression` con `StandardScaler`), desglose de aportes por feature y cálculo de disparidad entre grupos de talle con `MetricFrame`.
- **Streamlit:** interfaz conversacional interactiva con panel lateral de estado e inspección de evidencia RAG, SQLite y puntajes ML.
- **Por qué no se utiliza `DeepAgents`:** el problema tiene etapas de validación bien definidas (completitud de datos, umbral de evidencia y control duro de stock/presupuesto) y no requiere planificación abierta de subtareas, sistema de archivos virtual ni delegación a subagentes autónomos, lo cual además agregaría latencia e inestabilidad sobre modelos locales livianos.

### Diagrama de Flujo del Grafo

```mermaid
flowchart TD
    U[Mensaje del usuario] --> E[extraer: preferencias + prendas propias + memoria]
    E --> G[consultar_guias: RAG en ChromaDB con umbral 0.50]
    G --> R{enrutar_validacion}
    R -->|Tema ajeno| FD[fuera_de_dominio]
    R -->|Sin guias pertinentes| SE[sin_evidencia]
    R -->|Falta evento, prenda, talle o presupuesto| PD[pedir_datos]
    R -->|Datos completos| VI[verificar_inventario: fichas RAG + SQLite + score ML]
    VI -->|Hay opcion viable| GR1[generar_respuesta: distingue propias vs catalogo + cita GUIA]
    VI -->|Sin combinacion viable| GR2[generar_respuesta: diagnostica stock o presupuesto y consulta cambio]
```

## 3. Estructura del Repositorio

```text
.
├── init_db.py                  # Inicializa SQLite, colecciones ChromaDB y entrena el modelo ML
├── modelo_ml.py                # Dataset sintetico, clasificador LogisticRegression y explicabilidad
├── tools.py                    # Recuperadores ChromaDB con umbral y consultas estructuradas SQLite
├── agent.py                    # Grafo LangGraph, estado conversacional, memoria y validacion de salida
├── app.py                      # Interfaz web en Streamlit con panel de contexto y trazabilidad
├── evaluacion.py               # Benchmark de 7 casos, metricas RAG (Recall/MRR) y juez LLM local
├── analisis_extension.py       # Comparacion de rankings (NDCG@3), explicabilidad y fairness por talle
├── tests/test_sistema.py       # Tests automaticos con pytest sobre RAG, SQLite, ML y extraccion
├── resultados_evaluacion.json  # Salidas observadas y veredictos del benchmark
├── resultados_extension.json   # Resultados de ranking, explicabilidad y fairness
├── CAMBIOS.md                  # Bitacora detallada de problemas resueltos en la segunda iteracion
├── requirements.txt            # Dependencias con versiones fijadas (Python 3.12)
└── .env.example                # Configuracion de ejemplo sin credenciales
```

## 4. Datos, RAG y Modelo de Machine Learning

- **Procedencia de los datos:** datos sintéticos reproducibles generados por `init_db.py` y `modelo_ml.py` (`seed=42`).
  - `data/catalogo.db`: 16 productos y 58 filas de inventario por talle (`S`, `M`, `L`, `XL`, `XXL`), con atributos `tipo`, `color`, `material`, `temporada`, `formalidad`, `ocasiones`, `precio` y `stock`.
  - `data/chroma_db`: colección `guias_estilo` (8 guías con metadato `guia_id`) y colección `fichas_productos` (16 fichas descriptivas).
- **Estrategia de recuperación y umbral:** similitud coseno (`1 - distancia`) con `k=3` para guías y `k=10` con filtro por `tipo` para fichas de producto. Se calibró `RAG_MIN_SIMILARITY=0.50` tras medir que en `all-MiniLM-L6-v2` las consultas válidas superan `0.5206` mientras que las consultas fuera de dominio llegan como máximo a `0.4694`. En el set de evaluación de guías se obtuvo **`Recall@3 = 1.00`** y **`MRR@3 = 0.9375`**.
- **Modelo de ML (`modelo_ml.py`):** clasificador `LogisticRegression` con `StandardScaler` entrenado sobre 600 pares consulta-producto (480 train / 120 test) para predecir la variable binaria `compatible` a partir de 6 features (`coincide_ocasion`, `coincide_temporada`, `combina_color_propia`, `formalidad_acorde`, `ajuste_presupuesto`, `similitud_semantica`). Métricas sobre test: **`Accuracy = 0.9167`**, **`F1 = 0.9020`**, **`ROC-AUC = 0.9531`**.

## 5. Instalación y Ejecución Reproducible

### Servicios requeridos
- Python `3.12`.
- [Ollama](https://ollama.com/) ejecutándose localmente (`ollama serve` en `http://localhost:11434`).

### Pasos desde una copia limpia del repositorio

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
Copy-Item .env.example .env
```

Descargar el modelo en Ollama (por defecto `qwen2.5:latest`; en equipos con 8 GB de RAM se puede configurar `OLLAMA_MODEL=qwen2.5:1.5b` o `qwen2.5:3b` en `.env`):

```powershell
ollama pull qwen2.5:latest
```

Generar la base SQLite, construir los índices de ChromaDB y entrenar el modelo de compatibilidad:

```powershell
python init_db.py
```

### Iniciar la aplicación en Streamlit

```powershell
streamlit run app.py
```

Abrir `http://localhost:8501` en el navegador.

**Entradas preparadas para probar el flujo:**
- **Caso exitoso (con prenda propia):** *"Tengo un casamiento de noche y ya tengo un pantalon negro. Busco un saco en talle M, mi presupuesto es de 200."* (Seguimiento sugerido en la misma conversación: *"Prefiero algo en verde oscuro y bajo el presupuesto a 170."*)
- **Caso problemático (restricción de stock):** *"Tengo un casamiento de noche, busco el saco azul marino en talle L, mi presupuesto es 200."*
- **Caso problemático (evidencia insuficiente):** *"Necesito ropa para ir a esquiar a la nieve, soy talle M y tengo presupuesto de 500."*

### Repetir las validaciones y pruebas

```powershell
pytest -v
python evaluacion.py
python analisis_extension.py
```

## 6. Evaluación, Extensión y Hallazgos

### Resultados del Benchmark (`resultados_evaluacion.json`, corrido con `qwen2.5:1.5b`)

| Caso | Escenario | Acción observada | Validación estructural | Juez LLM (Fid. / Acc.) | Revisión manual |
| :--- | :--- | :--- | :--- | :--- | :--- |
| 1 | Típico con pantalón negro propio | `recomendar` (`S-001`, M, $150) | Aprobado | 1.0 / 1.0 | Aprobado: separa prenda propia, verifica stock (5 u.) y cita `[GUIA-04]` y `[GUIA-01]`. |
| 2 | Dato faltante (*"fiesta el sábado"*) | `preguntar_datos` | Aprobado | 0.0 / 0.0 | Aprobado (falso negativo del juez): pide evento, prenda, talle y presupuesto sin listar SKUs. |
| 3 | Evidencia insuficiente (esquiar) | `evidencia_insuficiente` | Aprobado | 1.0 / 1.0 | Aprobado: frena la recomendación e informa alcance del catálogo. |
| 4 | Stock agotado en color pedido (`S-001` talle L) | `sin_viables` (stock) | Aprobado | 1.0 / 1.0 | Aprobado: informa stock 0 en L y ofrece `S-003` ($175) y `S-005` ($130) en talle L. |
| 5 | Presupuesto insuficiente (`V-001` talle S con $100) | `sin_viables` (presupuesto) | Aprobado | 1.0 / 1.0 | Aprobado con observación de redacción: detecta el tope de $100 frente a $200 de `V-001`. |
| 6 | Multi-turno: cambia a verde oscuro y baja a $170 | `recomendar` (`S-004`, M, $160) | Aprobado | 1.0 / 1.0 | Aprobado: conserva evento, talle M y pantalón negro del turno 1. |
| 7 | Multi-turno: pide otra alternativa en talle L | `recomendar` (`S-005`, L, $130) | Aprobado | 1.0 / 1.0 | Aprobado: descarta `S-001` agotado en turno 1 (`S-003`) y cambia a `S-005` en turno 2. |

### Resultados de la Extensión (`resultados_extension.json`)

- **Comparación de ordenamientos (15 consultas):** la búsqueda semántica pura obtuvo **`NDCG@3 = 0.6612`** y `80%` de primer candidato viable; el ordenamiento por puntaje ML + filtro de stock alcanzó **`NDCG@3 = 1.0000`** y `100%` de primer candidato viable.
- **Explicabilidad:** los mayores pesos estandarizados del clasificador corresponden a `coincide_ocasion` (`2.63`), `ajuste_presupuesto` (`1.83`) y `coincide_temporada` (`1.03`), seguidos por `formalidad_acorde` (`0.67`), `combina_color_propia` (`0.49`) y `similitud_semantica` (`0.20`).
- **Fairness por grupo de talle (`fairlearn.metrics.MetricFrame`):** sobre 30 combinaciones evaluadas, el grupo `Estandar (S-M-L)` tuvo una tasa de cobertura viable de **`100%`** con precio mínimo promedio de **`$106.67`**, mientras que el grupo `Grande (XL-XXL)` cayó a **`25%`** de cobertura viable con precio mínimo promedio de **`$157.67`** (brecha entre grupos de `0.75`).

### Hallazgos concretos y revisión manual del juez
1. **Descalibración de un juez LLM liviano ante abstenciones (auditoría manual de Casos 2 y 5):** usando `qwen2.5:1.5b` como evaluador, el acuerdo con la validación estructural fue de `85.7%` (6/7). Al revisar manualmente el Caso 2 se comprobó que el asistente actuó bien (solicitó los datos faltantes sin recomendar), pero el juez puntuó `0.0` argumentando que pedir esos datos no era necesario; y en el Caso 5 copió literalmente el texto `"motivo breve"` del ejemplo JSON de la rúbrica. Esto confirma que los modelos chicos requieren validación determinista complementaria y calibración humana.
2. **Sensibilidad del umbral coseno al idioma del modelo de embeddings:** al mantener `all-MiniLM-L6-v2` sobre textos en español, las consultas ajenas al dominio arrojaron similitudes de hasta `0.4694`, por lo que un umbral bajo (`0.30`–`0.40`) seguía dejando pasar ruido; medir la distribución empírica permitió ubicar el corte en `0.50`.
3. **Sesgo de disponibilidad originado en los datos y no en el clasificador:** la caída de cobertura en talles `XL` y `XXL` proviene directamente del menor stock y mayor precio cargados en el inventario, no de los pesos del modelo de compatibilidad.

## 7. Limitaciones

- El catálogo, las guías y el dataset de entrenamiento del clasificador son sintéticos y de escala acotada para demostración académica.
- Con modelos locales muy pequeños (`qwen2.5:1.5b`), la redacción libre en casos de rechazo presupuestario puede introducir imprecisiones menores de estilo (por ejemplo escribir "euros" en lugar de pesos en el Caso 5), aunque los códigos y montos numéricos quedan acotados por la validación de salida.
- `all-MiniLM-L6-v2` está entrenado mayormente en inglés; para escalar el corpus en español convendría un modelo multilingüe como `paraphrase-multilingual-MiniLM-L12-v2`.
