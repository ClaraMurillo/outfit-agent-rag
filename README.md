# Asistente Conversacional de Vestuario (Tema 2)

Trabajo Práctico Grupal - Módulo 6 (Diplomatura Universitaria en Inteligencia Artificial)  
**Integrantes:** Juan Ignacio Sampedro, Clara Murillo y Juan Cruz Muñóz.

## 1. Problema, Usuarios y Alcance

El proyecto implementa y evalúa una prueba de concepto en Python para asistir a personas que necesitan armar un conjunto de ropa para un evento social o laboral (casamientos de noche o de día, cócteles, graduaciones, cenas formales o cumpleaños), combinando prendas que ya tienen en su guardarropa con productos disponibles en el catálogo de una tienda.

- **Usuarios destinatarios:** clientes de una tienda de indumentaria que buscan recomendaciones rápidas sin revisar todo el catálogo manualmente y necesitan certezas sobre talle, stock real y presupuesto total.
- **Alcance funcional:**
  1. Extracción y retención de preferencias y restricciones en múltiples turnos (evento, estación, prenda buscada, talle, presupuesto, color preferido, colores a evitar y prendas propias).
  2. Recuperación semántica (RAG) sobre guías de estilo identificadas (`GUIA-01` a `GUIA-08`) y fichas descriptivas de productos, con control de umbral para detectar consultas sin evidencia suficiente.
  3. Verificación estructurada en SQLite de talle, unidades en stock y precio, con diagnóstico automático de la restricción bloqueante cuando ninguna combinación es viable.
  4. Ordenamiento de candidatos mediante un modelo supervisado de Machine Learning (`LogisticRegression`), explicabilidad global/local de sus variables y análisis de equidad (*fairness*) por grupo de talle.

El detalle de los cambios y problemas resueltos a lo largo de las iteraciones del repositorio se documenta en [CAMBIOS.md](CAMBIOS.md).

## 2. Arquitectura y Rol de cada Framework

Siguiendo los criterios de diseño vistos en el curso sobre la escala de agencia, se optó por un **grafo híbrido con estado y `ToolNode` en LangGraph** en lugar de un loop ReAct abierto sin controles o de `DeepAgents`:

- **LangGraph:** orquesta el grafo de estados (`State`), conecta el nodo agente con `ToolNode` para la invocación de herramientas, consolida las decisiones de negocio en `evaluar_decision` y mantiene la memoria conversacional entre turnos mediante `InMemorySaver` (`thread_id`).
- **LangChain + Ollama (`langchain-ollama`):** conecta el LLM local (`OLLAMA_MODEL`, por defecto `qwen2.5:1.5b` en `.env.example` para equipos con 8 GB de RAM, configurable a `qwen2.5:3b` o `qwen2.5:latest`) para extracción estructurada (`with_structured_output` con Pydantic), selección de `@tool` (`bind_tools`) y redacción fundamentada de respuestas. Para la evaluación *LLM-as-a-judge* en `evaluacion.py` se separa un segundo parámetro (`OLLAMA_JUDGE_MODEL`, por defecto `qwen2.5:3b`, con respaldo a `OLLAMA_MODEL` si no se define).
- **ChromaDB + HuggingFace (`all-MiniLM-L6-v2`):** almacena y recupera por similitud coseno dos colecciones separadas (`guias_estilo` y `fichas_productos`).
- **SQLite (`sqlite3`):** fuente relacional estructurada (`data/catalogo.db`) que resuelve la consulta exacta de stock, talles y precios sobre 58 variantes de inventario.
- **scikit-learn + Fairlearn:** entrenamiento y evaluación del clasificador de compatibilidad (`LogisticRegression` con `StandardScaler`), desglose de aportes por feature (`permutation_importance` y log-odds locales) y cálculo de disparidad entre grupos de talle con `MetricFrame`.
- **Streamlit:** interfaz conversacional interactiva con panel lateral de estado e inspección de evidencia RAG, SQLite, puntajes ML y estado del grafo.
- **Por qué no se utiliza `DeepAgents`:** el problema tiene etapas de validación bien definidas (completitud de datos, umbral de evidencia y control duro de stock/presupuesto) y no requiere planificación abierta de subtareas, sistema de archivos virtual ni delegación a subagentes autónomos, lo cual además agregaría latencia e inestabilidad sobre modelos locales livianos.

### Diagrama de Flujo del Grafo

```mermaid
flowchart TD
    U[Mensaje del usuario] --> E[extraer: preferencias + prendas propias + memoria]
    E --> R1{enrutar_inicio}
    R1 -->|Tema ajeno| FD[fuera_de_dominio]
    R1 -->|En dominio| AT[agente_tools: LLM con @tools y tools_pendientes]
    AT -->|Invoca tool| T[tools: ToolNode]
    T -->|Faltan tools| AT
    AT -->|Sin tool_calls| EV[evaluar_decision: reutiliza ToolMessages + RAG + SQLite + score ML]
    T -->|Tools completas| EV
    EV --> GR[generar_respuesta: valida salida rigurosa o respaldo determinista]
```

### Toma de decisiones y división LLM vs. controles deterministas

En cada turno de la conversación el agente resuelve qué herramientas invocar y hacia qué acción bifurcar entre 6 caminos verificables:

1. **`fuera_de_dominio`:** rechaza pedidos ajenos al vestuario sin borrar las preferencias acumuladas en el `thread_id`.
2. **`evidencia_insuficiente`:** corta antes de consultar SQLite cuando la similitud RAG cae por debajo de `0.50` o la actividad no pertenece al catálogo (ej. esquiar).
3. **`preguntar_datos`:** frena y solicita únicamente los campos obligatorios faltantes (evento, prenda, talle o presupuesto) sin listar SKUs.
4. **`sin_viables`:** diagnostica la restricción exacta (`stock`, `presupuesto`, `sin_mas_en_color`, `sin_mas_alternativas`, `color_descartado` o `stock_talle`), expone alternativas reales y pregunta qué cambio acepta el cliente.
5. **`recomendar`:** combina recuperación RAG + verificación en SQLite + puntaje del clasificador ML, descarta candidatos agotados, sugiere complemento cuando entra en presupuesto y advierte choques estéticos con prendas propias.
6. **Validación de salida (`origen_respuesta`):** audita la redacción generada por el LLM para impedir alucinaciones de SKUs, precios, colores o monedas; si pasa todos los controles entrega la respuesta directa del modelo (`llm`) y, si falla, activa el respaldo verificado (`respaldo_determinista`).

| Responsabilidad | Qué resuelve el LLM (`Ollama`) | Qué garantiza LangGraph / controles deterministas |
| :--- | :--- | :--- |
| **Comprensión e intención** | Extracción estructurada (`PedidoExtraido` con Pydantic) ante redacciones abiertas. | Normalización de talles, montos, negaciones de color, prendas propias y memoria `excluidos`. |
| **Uso de herramientas** | Invocación real de `@tool` (`bind_tools` + `ToolNode`: `buscar_estilo`, `buscar_fichas_productos`, `consultar_inventario`) eligiendo llamadas y argumentos. | Reutilización de `ToolMessage`, revalidación del presupuesto en SQLite y respaldo cuando un modelo 1.5B omite una tool en turnos cortos. |
| **Respuesta y evaluación** | Redacción natural en español (`qwen2.5:1.5b`) y juicio *LLM-as-a-judge* (`qwen2.5:3b`). | Reglas anti-alucinación (`_validar_salida_rigurosa`), citas `[GUIA-XX]` válidas y registro transparente de `tools_decididas_llm` y `origen_respuesta`. |

## 3. Estructura del Repositorio

```text
.
├── init_db.py                  # Inicializa SQLite, colecciones ChromaDB y entrena el modelo ML
├── modelo_ml.py                # Dataset sintetico, clasificador LogisticRegression y explicabilidad
├── tools.py                    # Recuperadores ChromaDB con umbral y consultas estructuradas SQLite
├── agent.py                    # Grafo LangGraph, ToolNode, estado conversacional y validacion de salida
├── app.py                      # Interfaz web en Streamlit con panel de contexto y trazabilidad
├── evaluacion.py               # Benchmark de 14 casos (5 base + 9 multi-turno), metricas RAG (Recall/MRR) y juez LLM local
├── analisis_extension.py       # Comparacion de rankings (NDCG@3, Kendall Tau), explicabilidad y fairness
├── tests/test_sistema.py       # 16 tests automaticos con pytest sobre RAG, SQLite, ML, extraccion, flujos largos y validador
├── resultados_evaluacion.json  # Salidas observadas, trazas turno a turno y veredictos del benchmark (14 casos)
├── resultados_extension.json   # Resultados de ranking (20 consultas), explicabilidad y fairness
├── CAMBIOS.md                  # Bitacora detallada de problemas resueltos a lo largo de las 4 iteraciones
├── requirements.txt            # Dependencias con versiones fijadas (Python 3.12)
└── .env.example                # Configuracion de ejemplo sin credenciales
```

## 4. Datos, RAG y Modelo de Machine Learning

- **Procedencia de los datos:** datos sintéticos reproducibles generados por `init_db.py` y `modelo_ml.py` (`seed=42`).
  - `data/catalogo.db`: 16 productos y 58 filas de inventario por talle (`S`, `M`, `L`, `XL`, `XXL`), con atributos `tipo`, `color`, `material`, `temporada`, `formalidad`, `ocasiones`, `precio` y `stock`.
  - `data/chroma_db`: colección `guias_estilo` (8 guías con metadato `guia_id`) y colección `fichas_productos` (16 fichas descriptivas).
- **Estrategia de recuperación y umbral:** similitud coseno (`1 - distancia`) con `k=3` para guías y `k=8..10` con filtro por `tipo` para fichas de producto (cubriendo la totalidad de las prendas de cada categoría). Se calibró `RAG_MIN_SIMILARITY=0.50` tras medir que en `all-MiniLM-L6-v2` las consultas válidas superan `0.5206` mientras que las consultas fuera de dominio llegan como máximo a `0.4694`. En el set de evaluación de guías se obtuvo **`Recall@3 = 1.00`** y **`MRR@3 = 0.9375`**.
- **Modelo de ML (`modelo_ml.py`):** clasificador `LogisticRegression` con `StandardScaler` entrenado sobre 600 pares consulta-producto (480 train / 120 test) para predecir la variable binaria `compatible` a partir de 6 features (`coincide_ocasion`, `coincide_temporada`, `combina_color_propia`, `formalidad_acorde`, `ajuste_presupuesto`, `similitud_semantica`). Métricas sobre test: **`Accuracy = 0.9167`**, **`Precision = 0.8846`**, **`Recall = 0.9200`**, **`F1 = 0.9020`**, **`ROC-AUC = 0.9531`**.

## 5. Instalación y Ejecución Reproducible

### Servicios requeridos
- Python `3.12`.
- [Ollama](https://ollama.com/) ejecutándose localmente (`http://localhost:11434`).

### Pasos desde una copia limpia del repositorio

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
Copy-Item .env.example .env
```

Descargar los modelos en Ollama (`.env.example` configura `OLLAMA_MODEL=qwen2.5:1.5b` para el asistente liviano y `OLLAMA_JUDGE_MODEL=qwen2.5:3b` para el evaluador *LLM-as-a-judge*; si solo se desea descargar un modelo, basta con ajustar ambas variables al mismo nombre):

```powershell
ollama pull qwen2.5:1.5b
ollama pull qwen2.5:3b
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
- **Guiones de conversación larga (4 a 5 turnos en el mismo chat, validados en los Casos 9 a 14 de `evaluacion.py`):**
  - *De consulta vaga a conjunto con complemento (Caso 9):* `Tengo una fiesta el sábado, ¿qué me recomendás?` → `Casamiento de noche en verano, saco, M, 200` → `Te aclaro que ya tengo un pantalón negro y prefiero algo en verde oscuro.` → `Bajé el presupuesto a 150, acepto otro color.` → `Subo el presupuesto a 210 y quiero llevar el saco y una camisa.`
  - *Bloqueo de stock y agotamiento de alternativas (Caso 10):* `Tengo un casamiento de noche en verano y ya tengo pantalón negro. Busco el saco azul marino en talle L, presupuesto 200.` → `Acepto otro color en talle L, pero no quiero gris.` → repetir 3 veces `Mostrame otra alternativa distinta.` hasta disparar `sin_mas_alternativas`.
  - *Negociación progresiva en vestidos (Caso 11):* `Tengo un cóctel formal en verano, busco un vestido negro en talle S, mi presupuesto máximo es de 100.` → `Puedo subir a 150 y acepto otro color.` → `Mejor prefiero algo más formal en verde oscuro, subo el presupuesto a 230.` → `Al final prefiero el negro.`
  - *Advertencia de prenda propia y fairness en XXL (Caso 12):* `Tengo un casamiento de noche en invierno y ya tengo un pantalón beige. Busco un saco en talle M, presupuesto 230.` → `Tenés razón, entonces busco un pantalón negro en talle M, presupuesto 100.` → `Ahora busco un saco de cualquier color en talle XXL con presupuesto 200.` → `Ok, subo el presupuesto a 220.`
  - *Reordenamiento ML por cambio de estación/evento (Caso 13):* `Tengo un casamiento de noche en verano y tengo pantalón negro. Busco un saco talle M, presupuesto 230.` → `En realidad es en invierno.` → `Me acaban de avisar que es un casamiento de día en verano.` → `Mostrame otra alternativa distinta.`
  - *Interrupción fuera de dominio y recuperación (Caso 14):* `Tengo una graduación, ya tengo pantalón negro y busco un saco talle M con presupuesto 180.` → `Che, ¿me pasás una receta de empanadas?` → `Perdón, volvamos al saco: mejor en verde oscuro.` → `¿Y para ir a esquiar el mes que viene tenés ropa en talle M?`

### Repetir las validaciones y pruebas

```powershell
pytest -v
python evaluacion.py
python analisis_extension.py
```

## 6. Evaluación, Extensión y Hallazgos

### Resultados del Benchmark (`resultados_evaluacion.json`, asistente `qwen2.5:1.5b` + juez `qwen2.5:3b`)

Acuerdo entre la validación estructural y el juez LLM: **`100%` (`14/14` aprobados)**; archivos de evidencia y validación: `evaluacion.py`, `resultados_evaluacion.json`, `analisis_extension.py`, `resultados_extension.json`, `data/metricas_ml.json` y `tests/test_sistema.py` (`16/16` tests aprobados).

| Caso | Escenario | Acción final / Traza | Tools LLM (turno final) | Validación estructural | Juez LLM (Fid. / Acc.) | Revisión manual |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| 1 | Típico con pantalón negro propio | `recomendar` (`S-001`, M, $150) | `buscar_estilo`, `buscar_fichas_productos`, `consultar_inventario` | Aprobado | 1.0 / 1.0 | Aprobado: separa prenda propia, verifica stock (5 u.), explica criterio y cita `[GUIA-04]` y `[GUIA-01]`. |
| 2 | Dato faltante (*"fiesta el sábado"*) | `preguntar_datos` | `buscar_estilo` | Aprobado | 1.0 / 1.0 | Aprobado: pide evento, prenda, talle y presupuesto sin listar SKUs. |
| 3 | Evidencia insuficiente (esquiar) | `evidencia_insuficiente` | `buscar_estilo` | Aprobado | 1.0 / 1.0 | Aprobado: frena la recomendación e informa el alcance del catálogo. |
| 4 | Stock agotado en color pedido (`S-001` talle L) | `sin_viables` (`stock`, origen `llm`) | `buscar_estilo`, `buscar_fichas_productos`, `consultar_inventario` | Aprobado | 1.0 / 1.0 | Aprobado: respuesta redactada directamente por `1.5b`; informa stock 0 en L, ofrece `S-003` ($175) y `S-005` ($130) y pregunta qué cambio acepta. |
| 5 | Presupuesto insuficiente (`V-001` talle S con $100) | `sin_viables` (`presupuesto`) | `buscar_estilo`, `buscar_fichas_productos`, `consultar_inventario` | Aprobado | 1.0 / 1.0 | Aprobado: identifica el bloqueo ($100 vs. `V-001` $200 y `V-003` $145) y pregunta si acepta subir el tope. |
| 6 | Multi-turno (2 t.): verde oscuro y baja a $170 | `recomendar` (`S-004`, M, $160) | `buscar_estilo`, `buscar_fichas_productos`, `consultar_inventario` | Aprobado | 0.5 / 1.0 | Aprobado: conserva evento, talle M y pantalón negro del turno 1, aplica $170 y cita `[GUIA-04]`. |
| 7 | Multi-turno (2 t.): otra alternativa en talle L | `recomendar` (`S-005`, L, $130) | `buscar_estilo` *(respaldo completó)* | Aprobado | 0.5 / 0.5 | Aprobado: excluye SKU del turno 1 y propone `S-005` ($130 <= $200) citando `[GUIA-04]` y `[GUIA-01]`. |
| 8 | Multi-turno (2 t.): destrabe de stock sin gris | `recomendar` (`S-003`, L, $175) | `buscar_estilo` *(respaldo completó)* | Aprobado | 0.5 / 0.5 | Aprobado: turno 1 redactado por `llm` (`stock`), turno 2 libera azul marino, excluye grises y recomienda `S-003`. |
| 9 | **Largo (5 t.):** dato faltante → prenda propia → recorte → complemento | `T1:preguntar` → `T2:S-001` → `T3:S-004` → `T4:S-001 (llm)` → `T5:S-001 + C-001` ($200 <= $210) | `buscar_estilo`, `buscar_fichas_productos`, `consultar_inventario` | Aprobado | 1.0 / 1.0 | Aprobado: completa datos desde respuesta corta, mantiene pantalón negro propio y suma complemento `C-001` ($50) dentro del tope $210. |
| 10 | **Largo (5 t.):** stock agotado → 3 alternativas sin gris → agotamiento | `T1:stock` → `T2:S-003 (llm)` → `T3:S-004` → `T4:S-007` → `T5:sin_mas_alternativas` | `buscar_estilo` *(respaldo completó)* | Aprobado | 0.5 / 0.5 | Aprobado: recorre las 3 opciones viables sin repetir SKUs ni usar gris y en T5 diagnostica `sin_mas_alternativas` sin mentir falta de stock. |
| 11 | **Largo (4 t.):** negociación progresiva de presupuesto en vestidos | `T1:presupuesto` → `T2:V-003` ($145) → `T3:V-002` ($220) → `T4:V-001` ($200) | `buscar_estilo` *(respaldo completó)* | Aprobado | 0.5 / 0.5 | Aprobado *(auditoría del juez)*: cumple toda la trayectoria en talle S; el juez `3b` se contradijo afirmando que "$200 no coincide con $200". |
| 12 | **Largo (4 t.):** choque prenda propia + cambio prenda + fairness XXL | `T1:S-006 (adv. beige)` → `T2:P-001` → `T3:presupuesto XXL` → `T4:S-005 XXL` ($210) | `buscar_estilo` *(respaldo completó)* | Aprobado | 0.5 / 0.5 | Aprobado: dispara advertencia por pantalón beige en T1, cambia de prenda en T2 y evidencia en vivo la brecha XXL ($200 bloqueado → $220 viable). |
| 13 | **Largo (4 t.):** cambio de estación y evento con reordenamiento ML | `T1:S-001` (verano noche) → `T2:S-006` (invierno) → `T3:S-002` (día verano) → `T4:S-004` | `buscar_estilo` *(respaldo completó)* | Aprobado | 0.5 / 0.5 | Aprobado: el clasificador ML reordena los candidatos ante cada cambio de estación/evento y entrega una alternativa distinta en T4 citando `[GUIA-02]`. |
| 14 | **Largo (4 t.):** interrupción fuera de dominio, recuperación y sin evidencia | `T1:S-005` → `T2:fuera_de_dominio` → `T3:S-004` → `T4:evidencia_insuficiente` | `buscar_estilo` | Aprobado | 0.5 / 0.5 | Aprobado: rechaza receta en T2 sin perder memoria de graduación/M/$180, recupera en T3 (`S-004`) y frena ante esquí en T4 sin listar SKUs. |

### Resultados de la Extensión (`resultados_extension.json`)

- **Comparación de ordenamientos (20 consultas):** la búsqueda semántica pura obtuvo **`NDCG@3 = 0.6846`** y **`80%`** de primer candidato viable; el ordenamiento por puntaje ML + filtro de stock alcanzó **`NDCG@3 = 0.9748`** y **`100%`** de primer candidato viable (correlación de orden `Kendall Tau promedio = 0.3524`, confirmando un reordenamiento sustancial respecto a la similitud pura).
- **Explicabilidad:** los mayores pesos estandarizados del clasificador corresponden a `coincide_ocasion` (`2.6251`), `ajuste_presupuesto` (`1.8327`) y `coincide_temporada` (`1.0257`), seguidos por `formalidad_acorde` (`0.6745`), `combina_color_propia` (`0.4914`) y `similitud_semantica` (`0.2022`). Por `permutation_importance` (ROC-AUC), dominan `coincide_ocasion` (`0.2809`) y `ajuste_presupuesto` (`0.1346`).
- **Fairness por grupo de talle (`fairlearn.metrics.MetricFrame`):** sobre 30 combinaciones evaluadas (18 en `Estandar` y 12 en `Grande`), el grupo `Estandar (S-M-L)` tuvo una tasa de cobertura viable de **`100%`** con precio mínimo promedio de **`$106.67`**, mientras que el grupo `Grande (XL-XXL)` cayó a **`25%`** de cobertura viable con precio mínimo promedio de **`$157.67`** (brecha entre grupos de `0.75`).

### Hallazgos concretos y revisión manual del juez

1. **Separación entre modelo asistente (`qwen2.5:1.5b`) y juez (`qwen2.5:3b`) + auditoría manual de conversaciones largas (Casos 9 a 14):** usar `qwen2.5:1.5b` como juez provocaba falsos negativos masivos (`25%` de acuerdo con la validación estructural), mientras que separar el evaluador en `qwen2.5:3b` elevó el acuerdo a **`100%` (`14/14`)** manteniendo bajo consumo de RAM en el asistente. Sin embargo, al escalar el benchmark a conversaciones de 4–5 turnos, la auditoría manual mostró que `qwen2.5:3b` bajó varias notas a `0.5` cometiendo errores de lectura sobre historiales largos (por ejemplo, en el Caso 11 se contradijo escribiendo *"inventa un precio ($200) que no coincide con los datos verificados (precio $200)"*), confirmando la importancia de combinar validación estructural turno por turno con revisión humana. Asimismo, `origen_respuesta` muestra que `1.5b` pasó el control estricto de redacción en turnos clave (Caso 4, Caso 8 T1, Caso 9 T4 y Caso 10 T2) mientras que el respaldo determinista evitó alucinaciones o desvíos en el resto.
2. **Sensibilidad del umbral coseno al idioma del modelo de embeddings:** al mantener `all-MiniLM-L6-v2` sobre textos en español, las consultas ajenas al dominio arrojaron similitudes de hasta `0.4694`, por lo que un umbral bajo (`0.30`–`0.40`) seguía dejando pasar ruido; medir la distribución empírica permitió ubicar el corte en `0.50`.
3. **Sesgo de disponibilidad originado en los datos y no en el clasificador:** la caída de cobertura en talles `XL` y `XXL` proviene directamente del menor stock y mayor precio cargados en el inventario, no de los pesos del modelo de compatibilidad.

## 7. Limitaciones

- El catálogo, las guías y el dataset de entrenamiento del clasificador (600 filas) son sintéticos y de escala acotada para demostración académica.
- La memoria conversacional usa `InMemorySaver`, por lo que el historial persiste durante la sesión activa pero se reinicia al cerrar el proceso de Streamlit (para producción convendría `SqliteSaver` o una base documental NoSQL).
- En modelos locales muy livianos (`qwen2.5:1.5b`), el agente invoca las 3 tools en pedidos completos (Casos 1, 4, 5, 6 y 9), pero puede omitir `buscar_fichas_productos` o `consultar_inventario` en turnos cortos de seguimiento (Casos 7, 8 y 10–13), por lo que `evaluar_decision` mantiene un respaldo determinista y revalida el presupuesto contra SQLite.
- `all-MiniLM-L6-v2` está entrenado mayormente en inglés; para escalar el corpus en español convendría un modelo multilingüe como `paraphrase-multilingual-MiniLM-L12-v2`.
