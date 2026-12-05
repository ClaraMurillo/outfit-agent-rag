# Informe Técnico · Asistente Conversacional de Vestuario (Tema 2)

**Diplomatura Universitaria en Inteligencia Artificial · Módulo 6**  
**Trabajo Práctico Grupal:** Aplicaciones con agentes, LLMs, RAG y Machine Learning  
**Integrantes:** Juan Ignacio Sampedro, Clara Murillo y Juan Cruz Muñóz  
**Repositorio:** `https://github.com/ClaraMurillo/outfit-agent-rag`

---

## 1. Introducción

### 1.1 Planteo del problema

Al elegir vestuario para un evento social o laboral (un casamiento de noche o de día, un cóctel, una graduación, una cena formal o un cumpleaños), las personas suelen enfrentar dos dificultades simultáneas: integrar prendas que ya poseen en su guardarropa con productos disponibles en una tienda y comprobar si las opciones compatibles realmente existen en su talle, tienen stock vigente y se ajustan a su presupuesto.

Un modelo de lenguaje (LLM) utilizado de forma aislada no resuelve este problema de manera confiable: carece de acceso al inventario real, tiende a alucinar precios o disponibilidad y puede recomendar prendas inapropiadas cuando le falta información o cuando la consulta excede el catálogo. Por otro lado, un buscador tradicional basado únicamente en similitud semántica (RAG) puede recuperar prendas descriptivamente cercanas a la consulta pero agotadas o fuera del presupuesto del cliente.

### 1.2 Usuarios destinatarios y objetivo

- **Usuarios destinatarios:** clientes de una tienda de indumentaria que necesitan armar o completar un conjunto para una ocasión concreta mediante una conversación natural, con respuestas verificables antes de comprar.
- **Objetivo del trabajo:** diseñar, implementar y evaluar una prueba de concepto en Python que integre agentes basados en LLMs, herramientas (`@tool`), recuperación semántica (RAG), verificación sobre una base de datos estructurada (SQLite) y un modelo supervisado de Machine Learning (con análisis de explicabilidad y *fairness*), demostrando que el agente toma decisiones durante la interacción y produce recomendaciones auditables.

### 1.3 Alcance funcional

El sistema desarrollado cubre:
1. **Identificación y retención multi-turno de preferencias y restricciones:** tipo de evento, estación, prenda buscada, complemento opcional, talle, presupuesto máximo, color preferido, colores a evitar, prendas propias y productos ya mostrados.
2. **Recuperación semántica (RAG) con control de evidencia:** búsqueda por similitud coseno sobre dos colecciones diferenciadas (guías de estilo citables `GUIA-01` a `GUIA-08` y fichas descriptivas de 16 productos), con umbral calibrado (`0.50`) para frenar consultas sin respaldo.
3. **Verificación estructurada de inventario:** consulta exacta en SQLite de talle, stock y precio sobre 58 variantes, con diagnóstico explícito de la restricción bloqueante cuando ninguna combinación es viable y repregunta al usuario.
4. **Recomendación verificable y extensión de ML:** ordenamiento de candidatos por puntaje de compatibilidad (`LogisticRegression`), separación clara entre prendas propias y productos del catálogo (ID, talle, stock, precio y cita `[GUIA-XX]`), comparación cuantitativa contra búsqueda semántica pura, explicabilidad global/local y análisis de equidad (*fairness*) por grupo de talle.

---

## 2. Arquitectura y Decisiones de Implementación

### 2.1 Diseño agéntico híbrido según la escala de agencia

Una decisión central del proyecto fue elegir el nivel adecuado de agencia. En la primera iteración se partió de un loop ReAct libre con un LLM local liviano, lo cual produjo tres problemas graves: respuestas que recomendaban prendas de fiesta para ir a esquiar, listados de todo el catálogo cuando faltaban talle y presupuesto, y errores de formato o alucinación de datos.

Siguiendo el criterio de la **escala de agencia** trabajado en el módulo, se diseñó un **grafo híbrido con estado y `ToolNode` en LangGraph**. En esta arquitectura el LLM conserva autonomía en la comprensión de lenguaje natural, la invocación de herramientas (`bind_tools`) y la redacción fundamentada, mientras que el grafo y los controles deterministas aseguran el cumplimiento estricto de las reglas de negocio (completitud de datos, umbral RAG, stock real, presupuesto máximo y validación anti-alucinaciones).

### 2.2 Rol de cada framework y biblioteca

| Componente | Tecnología elegida | Función en el sistema |
| :--- | :--- | :--- |
| **Orquestación y estado** | `LangGraph` (`StateGraph`, `ToolNode`, `InMemorySaver`) | Define el flujo condicional entre nodos, ejecuta las `@tool` invocadas por el LLM y conserva la memoria conversacional por `thread_id`. |
| **Integración LLM** | `LangChain` + `langchain-ollama` (`Ollama`) | Conecta el modelo local (`qwen2.5:1.5b` para el asistente en equipos de 8 GB de RAM y `qwen2.5:3b` para *LLM-as-a-judge*), usando `with_structured_output` (Pydantic) y `bind_tools`. |
| **Recuperación RAG** | `ChromaDB` + `HuggingFaceEmbeddings` (`all-MiniLM-L6-v2`) | Indexa y consulta por similitud coseno las colecciones `guias_estilo` y `fichas_productos`. |
| **Base estructurada** | `SQLite` (`sqlite3`) | Almacena la tabla `inventario` (`data/catalogo.db`) con 58 variantes exactas de talle, precio y stock. |
| **Machine Learning y Fairness** | `scikit-learn` (`Pipeline`, `StandardScaler`, `LogisticRegression`, `permutation_importance`) + `Fairlearn` (`MetricFrame`) | Entrena el clasificador de compatibilidad, calcula aportes locales (*log-odds*) e importancia global, y mide disparidad de cobertura por grupo de talle. |
| **Interfaz de demostración** | `Streamlit` | Expone la conversación y 3 pestañas de auditoría visual (recomendación verificable, ranking/explicabilidad/*fairness* y estado JSON del grafo). |
| **Validación automatizada** | `pytest` + scripts de benchmark (`evaluacion.py`, `analisis_extension.py`) | Ejecuta 16 tests unitarios/integración, 14 casos conversacionales con juez LLM y 20 escenarios de ranking. |

**Por qué no se utilizó `DeepAgents`:** el dominio de asesoramiento de vestuario sobre un catálogo acotado posee etapas de validación bien definidas (extracción, recuperación RAG, verificación en SQLite, puntaje ML y control de salida) y no requiere planificación abierta de subtareas de largo horizonte, sistema de archivos virtual ni delegación entre subagentes autónomos. Incorporar `DeepAgents` sobre modelos locales pequeños (`1.5B`–`3B`) aumentaría la latencia y la variabilidad sin aportar capacidades necesarias para el caso de uso.

### 2.3 Diagrama de flujo del grafo

```mermaid
flowchart TD
    U[Mensaje del usuario] --> E[extraer: preferencias, prendas propias, colores a evitar y memoria]
    E --> R1{enrutar_inicio}
    R1 -->|Tema ajeno| FD[fuera_de_dominio: rechaza sin perder memoria]
    R1 -->|En dominio| AT[agente_tools: LLM con bind_tools y tools_pendientes]
    AT -->|Invoca tool_calls| T[tools: ToolNode ejecuta @tools]
    T -->|Faltan tools| AT
    AT -->|Sin tool_calls| EV[evaluar_decision: reutiliza ToolMessages + umbral RAG + SQLite + score ML]
    T -->|Tools completas| EV
    EV --> GR[generar_respuesta: redaccion LLM + validacion rigurosa o respaldo determinista]
    FD --> FIN((Fin del turno))
    GR --> FIN
```

### 2.4 Toma de decisiones y división LLM vs. controles deterministas

En cada turno el agente decide tanto qué herramientas invocar como qué acción ejecutar entre **6 caminos verificables**:

1. **`fuera_de_dominio`:** frena consultas ajenas al vestuario (ej. recetas de cocina) conservando intacto el estado de la conversación previa.
2. **`evidencia_insuficiente`:** detiene el flujo antes de tocar SQLite cuando la similitud coseno máxima del RAG es menor a `0.50` o la actividad está fuera del alcance del catálogo (ej. esquiar o despedida de soltero).
3. **`preguntar_datos`:** cuando falta tipo de evento concreto, prenda buscada, talle o presupuesto, solicita únicamente lo faltante sin listar SKUs.
4. **`sin_viables`:** diagnostica la causa exacta del bloqueo (`stock`, `presupuesto`, `sin_mas_en_color`, `sin_mas_alternativas`, `color_descartado` o `stock_talle`), muestra alternativas reales si existen y pregunta qué cambio acepta el cliente.
5. **`recomendar`:** selecciona la prenda mejor puntuada por el modelo ML dentro de las opciones viables, descarta automáticamente candidatos agotados, sugiere un complemento acorde si el usuario pide dos prendas y entra en presupuesto, y emite advertencias si una prenda propia choca con la etiqueta del evento.
6. **Control de salida (`origen_respuesta`):** audita la redacción del LLM; si cumple todas las restricciones se publica tal cual (`llm`), y si intenta inventar códigos, precios, colores o monedas se sustituye por un texto de respaldo verificado (`respaldo_determinista`).

| Responsabilidad | Qué resuelve el LLM (`Ollama`) | Qué garantizan LangGraph y los controles deterministas |
| :--- | :--- | :--- |
| **Extracción de preferencias** | Extracción estructurada (`PedidoExtraido`) ante redacciones abiertas. | Normalización de talles, presupuestos, múltiples prendas propias, colores negados, modo `esperando_datos` en turno 2 y lista `excluidos`. |
| **Ejecución de herramientas** | Decisión real de `tool_calls` y argumentos mediante `bind_tools` + `ToolNode`. | Parseo de `ToolMessage`, revalidación obligatoria del presupuesto en SQLite y respaldo si un modelo `1.5B` omite una tool en turnos cortos. |
| **Redacción y verificación** | Generación en lenguaje natural (`qwen2.5:1.5b`) y juicio *LLM-as-a-judge* (`qwen2.5:3b`). | Validador `_validar_salida_rigurosa` (SKUs, talle, precio, moneda, citas `[GUIA-XX]`, ausencia de menciones técnicas) y trazabilidad (`tools_decididas_llm`, `origen_respuesta`). |

---

## 3. Desarrollo Técnico de los Componentes

### 3.1 Datos, persistencia y preparación reproducible (`init_db.py`)

Toda la generación de datos es sintética, determinista (`seed=42`) e idempotente al ejecutar `python init_db.py`:
- **Catálogo estructurado (`data/catalogo.db`):** tabla `inventario` con **16 productos** y **58 variantes por talle** (`S`, `M`, `L`, `XL`, `XXL`). Cada fila guarda `id_producto`, `nombre`, `tipo`, `color`, `material`, `temporada`, `formalidad` (escala 1 a 5), `ocasiones`, `talle`, `precio` y `stock`. Incluye a propósito quiebres de stock (como `S-001` agotado en talle `L` y `XL`) y menor disponibilidad con precios más altos en talles `XL`/`XXL` para evaluar escenarios de bloqueo y *fairness*.
- **Corpus vectorial (`data/chroma_db`):** borra y reconstruye desde cero dos colecciones separadas en ChromaDB con distancia coseno (`hnsw:space: cosine`) para evitar la duplicación de fragmentos al reiniciar la aplicación:
  - `guias_estilo`: 8 guías identificadas (`GUIA-01` a `GUIA-08`) sin códigos de inventario incrustados en el texto, de modo que las reglas de etiqueta queden desacopladas del stock.
  - `fichas_productos`: 16 fichas descriptivas con metadatos estructurados (`id_producto`, `tipo`, `color`, `material`, `temporada`, `formalidad`, `ocasiones`).
- **Persistencia de conversación:** `InMemorySaver` de LangGraph indexado por `thread_id`. No se incorporó una base NoSQL adicional porque SQLite resuelve el inventario relacional con consultas exactas y `InMemorySaver` cubre las sesiones de la PoC (en producción sería reemplazable por `SqliteSaver` o una base documental NoSQL).

### 3.2 Estrategia RAG y calibración del umbral (`tools.py`)

La recuperación semántica utiliza `all-MiniLM-L6-v2` con carga diferida (`@lru_cache`) y convierte la distancia coseno devuelta por ChromaDB en similitud (`sim = 1 - dist`):
- `recuperar_guias(consulta, k=3, umbral=0.50)`: filtra cualquier guía cuya similitud sea inferior a `RAG_MIN_SIMILARITY=0.50`. Ese valor no se eligió arbitrariamente: al medir la distribución real de `all-MiniLM-L6-v2` sobre consultas en español, las consultas válidas del dominio arrojaron similitudes de **`0.5206` en adelante**, mientras que consultas fuera de dominio (esquí, fútbol, cocina) llegaron como máximo a **`0.4694`**.
- `recuperar_fichas_productos(consulta, tipo_prenda, k=10)`: aplica filtro por metadato `tipo` y usa `k=10` (cubriendo los 7 sacos y todas las prendas de cada categoría sin dejar productos fuera del cálculo de similitud).

### 3.3 Herramientas (`@tool`), verificación en SQLite y revalidación (`tools.py` y `agent.py`)

El agente dispone de tres `@tool` registradas en `ToolNode`:
- `buscar_estilo(query)`: devuelve las guías pertinentes con sus códigos `[GUIA-XX]` o `SIN_EVIDENCIA_SUFICIENTE`.
- `buscar_fichas_productos(query, tipo_prenda)`: devuelve el JSON de fichas candidatas con `similitud_semantica`.
- `consultar_inventario(id_producto, tipo_prenda, talle, presupuesto_maximo)`: consulta `data/catalogo.db` y etiqueta cada variante como `viable`, `agotado` o `excede_presupuesto`.

En `nodo_evaluar_decision`, el grafo parsea directamente los `ToolMessage` devueltos por `ToolNode` y **recalcula siempre `viable` y `estado` contra el presupuesto real almacenado en `preferencias`**, evitando que una omisión de argumentos por parte del LLM `1.5B` permita recomendar productos que superan el tope del usuario.

### 3.4 Memoria multi-turno, diagnóstico de bloqueos y validador anti-alucinaciones (`agent.py`)

- **Estado conversacional (`State`):** persiste `preferencias`, `prendas_propias`, `colores_evitar`, `excluidos`, `recomendacion`, `bloqueo`, `tools_decididas_llm`, `tools_usadas`, `origen_respuesta` y `llm_disponible`.
- **Seguimiento natural en turnos cortos:** cuando el turno previo fue `preguntar_datos`, el extractor activa `esperando_datos=True` para comprender respuestas telegráficas como `"Casamiento de noche en verano, saco, M, 200"` sin requerir la palabra `"talle"` ni el símbolo `"$"`. Al pedir una alternativa (`"Mostrame otra alternativa distinta"`), agrega el SKU anterior a `excluidos`; al cambiar de prenda, talle o color preferido, limpia `excluidos` para no arrastrar restricciones obsoletas.
- **Diagnóstico granular (`_diagnosticar_restriccion`):** distingue con precisión seis situaciones de bloqueo (`stock`, `presupuesto`, `sin_mas_en_color`, `sin_mas_alternativas`, `color_descartado` y `stock_talle`), proponiendo alternativas reales verificadas en SQLite.
- **Guardrails de redacción (`_validar_salida_rigurosa`):** bloquea divisas ajenas (euros/dólares), menciones técnicas (`json`, `el usuario`, nombres internos), SKUs o guías no presentes en los hechos del turno, números mayores o iguales a 10 que no correspondan a precios/stock/presupuesto reales y colores inventados; además verifica la presencia obligatoria de talle, precio principal, complemento (si aplica) y cita `[GUIA-XX]`.

### 3.5 Modelo de Machine Learning, explicabilidad y fairness (`modelo_ml.py` y `analisis_extension.py`)

- **Dataset y modelo (`modelo_ml.py`):** genera 600 pares sintéticos consulta–producto (`data/entrenamiento_compatibilidad.csv`), divide 80/20 estratificado (`480` train / `120` test) y entrena un `Pipeline([StandardScaler(), LogisticRegression(random_state=42)])` sobre 6 variables: `coincide_ocasion`, `coincide_temporada`, `combina_color_propia`, `formalidad_acorde`, `ajuste_presupuesto` y `similitud_semantica`.
- **Explicabilidad:** calcula coeficientes estandarizados e importancia por permutación (`permutation_importance` con `scoring="roc_auc"`, `n_repeats=15`) a nivel global, y descompone cada predicción individual en aportes *log-odds* (`z_i * coef_i`) a nivel local.
- **Comparación de rankings y Fairness (`analisis_extension.py`):** compara en 20 consultas independientes el ordenamiento por similitud semántica pura contra el puntaje ML + filtro de stock usando `NDCG@3` (con una función de relevancia estilística independiente), tasa de 1.º candidato viable y correlación de orden `Kendall Tau`. Adicionalmente evalúa equidad por grupo de talle (`Estandar (S-M-L)` vs. `Grande (XL-XXL)`) con `fairlearn.metrics.MetricFrame` sobre 30 combinaciones de prenda y presupuesto.

---

## 4. Guía de Uso e Interfaz para la Cátedra

### 4.1 Servicios requeridos y puesta en marcha

- **Python:** `3.12` (fijado en `.python-version`) y dependencias exactas en `requirements.txt`.
- **Ollama local:** ejecutándose en `http://localhost:11434`. `.env.example` configura el esquema dual `OLLAMA_MODEL=qwen2.5:1.5b` (asistente liviano apto para 8 GB de RAM) y `OLLAMA_JUDGE_MODEL=qwen2.5:3b` (juez evaluador).

Pasos desde una copia limpia del repositorio en PowerShell:

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
Copy-Item .env.example .env

ollama pull qwen2.5:1.5b
ollama pull qwen2.5:3b

python init_db.py
streamlit run app.py
```

La interfaz queda disponible en `http://localhost:8501`. Si faltan los datos de `data/` o si Ollama no está respondiendo, `app.py` informa la situación mediante carteles explícitos (`st.error` / `st.warning`) en lugar de fallar con trazas crudas.

### 4.2 Organización de la interfaz en Streamlit (`app.py`)

- **Barra lateral izquierda:** muestra en vivo el contexto retenido en la sesión (`Evento`, `Estacion`, `Prenda buscada`, `Talle`, `Presupuesto`, `Color pedido`, `Colores descartados` y `Prendas propias`), botón para reiniciar conversación y **5 botones de Casos rápidos** (caso exitoso, dato faltante, stock agotado en talle `L`, presupuesto insuficiente y fuera de catálogo/esquí).
- **Pestaña 1 · Chat:** conversación multi-turno con sugerencias rápidas contextuales según la acción del último turno (pedir alternativa, cambiar color, destrabar stock o ajustar presupuesto).
- **Pestaña 2 · Recomendación Verificable:** tarjetas visuales diferenciando prendas `CATALOGO` (borde sólido con ID, talle, stock y precio) de prendas `TUYO` (borde punteado, `$0`), indicador y barra de presupuesto, tabla de comparación lado a lado contra el siguiente candidato viable o descartado, y desplegable con la consulta SQL exacta y las guías `[GUIA-XX]` recuperadas. Cuando ocurre un bloqueo, muestra la matriz de verificación por prenda en el talle pedido.
- **Pestaña 3 · Ranking, Explicabilidad y Fairness:** barra del pipeline ejecutado en el turno actual, diagrama *slopegraph* comparando el orden RAG puro contra ML + stock, gráfico de aportes locales (*log-odds*), benchmark global `NDCG@3`, importancia de features y tabla de *fairness* por grupo de talle.
- **Pestaña 4 · Estado { }:** inspección JSON completa del estado del grafo (`thread_id`, `accion`, `origen_respuesta`, `llm_disponible`, `tools_decididas_por_llm`, `tools_ejecutadas`, `preferencias`, `recomendacion` y `bloqueo`).

### 4.3 Repetición de pruebas y validaciones

```powershell
pytest -v
python analisis_extension.py
python evaluacion.py
```

---

## 5. Recorrido Detallado de una Conversación Completa en la Interfaz (Caso 9)

Para ilustrar de forma integral el funcionamiento del sistema se seleccionó el **Caso 9 (5 turnos)**, ya que ejercita en una misma sesión prácticamente todas las capacidades exigidas por el enunciado: detección de datos faltantes, comprensión de respuesta corta en turno 2, incorporación de prenda propia, cambio de color preferido, recorte de presupuesto con liberación de color, armado de conjunto con complemento dentro del presupuesto, ejecución real de las 3 `@tool`, reordenamiento ML, explicabilidad local y auditoría de estado.

### 5.1 Evolución turno por turno

- **Turno 1 (Dato faltante):** el usuario escribe *"Tengo una fiesta el sabado, ¿que me recomendas?"*. El agente detecta que el evento es indefinido y faltan prenda, talle y presupuesto, por lo que ejecuta `preguntar_datos` sin consultar SQLite ni sugerir ningún producto del catálogo.

![Turno 1 en Streamlit: detección de dato faltante](docs/capturas/01_chat_turno1_dato_faltante.png)

- **Turno 2 (Completitud en respuesta corta):** el usuario responde *"Casamiento de noche en verano, saco, M, 200"*. El modo `esperando_datos` extrae los cinco atributos, invoca RAG + SQLite + ML y recomienda **`S-001`** (Saco sastrero azul marino, lana tropical, talle `M`, 5 u., `$150`, margen `$50`) citando `[GUIA-01]` y `[GUIA-02]`.
- **Turno 3 (Incorporación de prenda propia y preferencia de color):** el usuario agrega *"Te aclaro que ya tengo un pantalon negro y prefiero algo en verde oscuro."* Conservando evento, verano, talle `M` y presupuesto `$200`, el agente registra `pantalon negro` como prenda propia y cambia la recomendación a **`S-004`** (Saco mezcla lino verde oscuro, talle `M`, 3 u., `$160`) citando `[GUIA-04]`.
- **Turno 4 (Recorte de presupuesto y liberación de color):** el usuario indica *"Baje el presupuesto a 150, acepto otro color."* El agente libera `verde oscuro`, descarta `S-004` (`$160 > $150`) y propone **`S-001`** (`$150`, margen `$0`) manteniendo el pantalón negro propio.
- **Turno 5 (Aumento de presupuesto y conjunto con complemento):** el usuario cierra con *"Subo el presupuesto a 210 y quiero llevar el saco y una camisa."* El agente selecciona **`S-001`** (`$150`) como prenda principal y ordena por ML el complemento disponible dentro del margen restante (`$60`), sumando **`C-001`** (Camisa popelina blanca, talle `M`, 10 u., `$50`), con total **`$200`** dentro de **`$210`** (`$10` disponibles) y citando `[GUIA-04]`.

![Conversación completa de 5 turnos del Caso 9 y contexto retenido en barra lateral](docs/capturas/02_chat_conversacion_5_turnos.png)

### 5.2 Verificabilidad de la recomendación

En la pestaña **Recomendación Verificable**, el cliente visualiza de inmediato qué prendas son del catálogo (`S-001` y `C-001`) y cuál es propia (`Pantalon negro`, `$0`), comprueba el consumo del presupuesto (`$200` de `$210`), compara el puntaje ML de `S-001` (`0.9774`) frente a la siguiente opción viable (`S-003`, `0.9521`), e inspecciona la consulta SQL exacta junto con el texto completo de `[GUIA-04]` (`similitud 0.7073`).

![Pestaña Recomendación Verificable: tarjetas, presupuesto, comparación, SQL y guía citada](docs/capturas/03_recomendacion_verificable.png)

### 5.3 Evidencia de reordenamiento ML, explicabilidad y fairness

La pestaña **Ranking, Explicabilidad y Fairness** muestra en el panel superior que el LLM decidió e invocó las 3 `@tool` (`buscar_estilo`, `buscar_fichas_productos`, `consultar_inventario`). El diagrama *slopegraph* evidencia con claridad el aporte del modelo de Machine Learning + SQLite: en similitud semántica pura (RAG), `S-002` (gris claro, formalidad baja) aparecía 1.º (`0.54`), `S-006` (terciopelo bordó de invierno, excedido de presupuesto) aparecía 2.º (`0.51`) y `S-001` quedaba **7.º (`0.40`)**; tras aplicar el clasificador ML y la verificación de inventario, **`S-001` salta al 1.º puesto (`0.98`)** impulsado por `coincide_ocasion` (`+1.83`) y `ajuste_presupuesto` (`+1.14`), mientras `S-006` desciende al último lugar en rojo punteado (`excede_presupuesto`). En la parte inferior se visualizan el benchmark global `NDCG@3` y la brecha de *fairness* por talle (`0.75`).

![Pestaña Ranking, Explicabilidad y Fairness: pipeline, slopegraph, aportes locales y MetricFrame](docs/capturas/04_ranking_explicabilidad_fairness.png)

### 5.4 Auditoría del estado interno del grafo

Finalmente, la pestaña **Estado { }** permite verificar el registro completo de `thread_id`, `accion`, `origen_respuesta`, `llm_disponible`, `tools_decididas_por_llm`, `tools_ejecutadas`, las preferencias consolidadas, las `features_ml` y los `aportes_ml` exactos del producto principal y del complemento.

![Pestaña Estado del grafo: trazabilidad completa en JSON](docs/capturas/05_estado_grafo.png)

---

## 6. Estrategia de Pruebas y Suite de Tests Planteados

Para validar el sistema de forma rigurosa se implementó una estrategia en **cuatro niveles complementarios**, respaldada por los archivos `tests/test_sistema.py`, `evaluacion.py`, `resultados_evaluacion.json`, `analisis_extension.py`, `resultados_extension.json` y `data/metricas_ml.json`.

### 6.1 Suite de 16 tests automáticos (`tests/test_sistema.py`)

Se plantearon **16 pruebas unitarias y de integración** ejecutables con `pytest -v` (sin requerir Ollama activo, en ~15–25 segundos), organizadas por subsistema:

| Grupo | Tests implementados | Qué verifican exactamente |
| :--- | :--- | :--- |
| **RAG y umbral** | `test_umbral_rag_filtra_consulta_esqui`, `test_rag_recupera_guia_casamiento_noche`, `test_buscar_fichas_productos_cubre_todos_los_sacos` | Que una consulta ajena obtenga similitud `< 0.50` y lista vacía; que una consulta de casamiento recupere `GUIA-01`/`GUIA-04` con similitud `>= 0.50`; y que `buscar_fichas_productos` (`k=10`) devuelva los 7 sacos del catálogo (`S-001`..`S-007`). |
| **Inventario y revalidación SQLite** | `test_sqlite_distingue_agotado_y_viable`, `test_revalidacion_presupuesto_al_reutilizar_tool_inventario` | Que `S-001` sea `agotado` en `L` y `viable` en `M`; y que `nodo_evaluar_decision` recalcule `viable`/`estado` contra el presupuesto real (`$100`) incluso si un `ToolMessage` previo vino sin tope (`presupuesto_maximo=0`). |
| **Modelo ML** | `test_modelo_ml_asigna_mayor_puntaje_a_opcion_compatible` | Que el clasificador asigne mayor `compat_score` a `S-001` (saco formal de noche) que a `S-007` (saco beige informal) y devuelva los aportes por feature. |
| **Extracción y reglas de dominio** | `test_normalizador_extrae_prenda_propia_talle_y_presupuesto`, `test_normalizador_detecta_negacion_color_y_liberacion`, `test_normalizador_multiples_prendas_y_variantes_talle_presupuesto`, `test_normalizador_respuestas_cortas_en_turno_2`, `test_advertencia_choque_prenda_propia_beige_de_noche`, `test_extracto_guia_omite_solo_titulo_y_conserva_explicacion` | Extracción de prenda propia simple y múltiple (incluyendo colores compuestos como `pantalon azul marino`), variantes de talle (`en L`, `uso M`), variantes de presupuesto (`no mas de 180`, `200.0`, `tengo 180`), respuestas cortas en turno 2 (`Casamiento de noche, saco, M, 200`), negación/liberación de color, advertencia de pantalón beige de noche y recorte correcto del cuerpo explicativo de las guías. |
| **Guardrails y diagnóstico de bloqueos** | `test_validador_rechaza_euros_y_colores_inventados`, `test_diagnosticar_restriccion_alternativas_agotadas_y_color_descartado` | Rechazo de euros, colores inventados, menciones `"del JSON"` y tercera persona (`"El usuario..."`); y diferenciación correcta de `sin_mas_alternativas` y `color_descartado`. |
| **Integración multi-turno end-to-end** | `test_flujos_conversacion_larga_casos_9_a_14`, `test_otra_alternativa_con_color_unico_informa_sin_mas_en_color` | Ejecución completa sobre el grafo de los 6 escenarios largos (26 turnos totales) verificando acciones y SKUs turno por turno, más el caso de regresión en que se pide otra alternativa teniendo fijado un color de único SKU (`S-004` verde oscuro → `sin_mas_en_color` → destrabe a `S-001`). |

### 6.2 Benchmark conversacional de 14 casos y *LLM-as-a-judge* (`evaluacion.py`)

Superando ampliamente el mínimo de 5 casos solicitado por el enunciado, se diseñó un benchmark de **14 escenarios** divididos en tres bloques:
- **Casos 1 a 5 (escenarios base del enunciado):** caso típico con prenda propia (`1`), dato faltante (`2`), evidencia insuficiente en RAG (`3`), restricción de stock en color puntual (`4`) y restricción incumplida de presupuesto (`5`).
- **Casos 6 a 8 (conversaciones de 2 turnos):** cambio de color y recorte de presupuesto (`6`), pedido de otra alternativa en talle `L` descartando agotado (`7`), y destrabe de stock combinado con negación de color (`8`).
- **Casos 9 a 14 (conversaciones largas de 4 a 5 turnos):** flujo completo de dato faltante a conjunto con complemento (`9`), bloqueo de stock hasta agotar las 3 alternativas sin gris (`10`), negociación progresiva de presupuesto en vestidos (`11`), advertencia de choque estético + cambio de prenda + brecha en talle `XXL` (`12`), cambio de estación y evento con reordenamiento ML (`13`), e interrupción fuera de dominio con recuperación del hilo y cierre por evidencia insuficiente (`14`).

Cada caso se evalúa doblemente:
1. **Validación estructural determinista (`validar_estructuralmente`):** verifica acción esperada, ausencia de divisas ajenas, uso de tools, ausencia de SKUs cuando corresponde frenar, stock positivo, respeto de talle y presupuesto, cita válida de `[GUIA-XX]`, distinción de prenda propia, no repetición de SKU y consistencia turno por turno (`acciones_por_turno`, `sku_por_turno`, `turnos_skus_distintos`, `complemento_esperado` y `advertencia_choque_turno1`).
2. **Evaluador *LLM-as-a-judge*:** ejecuta `qwen2.5:3b` (`temperature=0`, `format="json"`) con una rúbrica explícita que califica `fidelidad` y `accion_adecuada` en `{cumple: 1.0, parcial: 0.5, incumple: 0.0}` y exige una justificación textual; se considera aprobado por el juez cuando ambos puntajes son `>= 0.5`. El prompt literal del juez queda almacenado en `resultados_evaluacion.json`.

---

## 7. Análisis de Resultados y Hallazgos

### 7.1 Evaluación de recuperación RAG

Sobre 8 consultas de dominio (una por guía) y 3 consultas fuera de dominio:
- **`Recall@3 = 1.0000`** (en el 100% de las consultas la guía esperada figura entre las 3 recuperadas).
- **`MRR@3 = 0.9375`** (la guía esperada aparece en 1.º lugar en 7 de 8 consultas y en 2.º lugar en la restante).
- **Separación de similitud:** mínimo dentro del dominio = **`0.5206`**; máximo fuera de dominio = **`0.4694`** → margen limpio para fijar `RAG_MIN_SIMILARITY = 0.50`.

### 7.2 Resultados del benchmark de 14 casos (`resultados_evaluacion.json`)

- **Tests automáticos (`pytest`):** **`16 / 16` aprobados**.
- **Validación estructural del benchmark:** **`14 / 14` aprobados (`100%`)**.
- **Acuerdo juez LLM (`qwen2.5:3b`) vs. validación estructural:** **`100%` (`14 / 14` aprobados)**.

| Caso | Escenario | Traza / Acción final | Tools decididas por LLM (turno final) | Validación estructural | Juez LLM (Fid. / Acc.) | Revisión manual |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| 1 | Típico con pantalón negro propio | `recomendar` (`S-001`, M, `$150`) | `buscar_estilo`, `buscar_fichas_productos`, `consultar_inventario` | Aprobado | `1.0 / 1.0` | Separa prenda propia, verifica 5 u., explica criterio y cita `[GUIA-04]` y `[GUIA-01]`. |
| 2 | Dato faltante (*"fiesta el sábado"*) | `preguntar_datos` | `buscar_estilo` | Aprobado | `1.0 / 1.0` | Pide evento, prenda, talle y presupuesto sin listar SKUs. |
| 3 | Evidencia insuficiente (esquiar) | `evidencia_insuficiente` | `buscar_estilo` | Aprobado | `1.0 / 1.0` | Frena la recomendación e informa el alcance del catálogo. |
| 4 | Stock agotado (`S-001` talle L) | `sin_viables` (`stock`, origen `llm`) | `buscar_estilo`, `buscar_fichas_productos`, `consultar_inventario` | Aprobado | `1.0 / 1.0` | Redactado directamente por `1.5b`: informa stock 0 en `L`, ofrece `S-003` (`$175`) y `S-005` (`$130`) y repregunta. |
| 5 | Presupuesto insuficiente (`V-001` S con `$100`) | `sin_viables` (`presupuesto`) | `buscar_estilo`, `buscar_fichas_productos`, `consultar_inventario` | Aprobado | `1.0 / 1.0` | Identifica el bloqueo (`$100` vs. `V-001` `$200` y `V-003` `$145`) y pregunta si sube el tope. |
| 6 | Multi-turno (2 t.): verde oscuro y baja a `$170` | `recomendar` (`S-004`, M, `$160`) | `buscar_estilo`, `buscar_fichas_productos`, `consultar_inventario` | Aprobado | `0.5 / 1.0` | Conserva evento, talle `M` y pantalón negro del turno 1, respeta `$170` y cita `[GUIA-04]`. |
| 7 | Multi-turno (2 t.): otra alternativa en L | `recomendar` (`S-005`, L, `$130`) | `buscar_estilo` *(respaldo completó)* | Aprobado | `0.5 / 0.5` | Excluye SKU del turno 1 y propone `S-005` (`$130 <= $200`) citando `[GUIA-04]` y `[GUIA-01]`. |
| 8 | Multi-turno (2 t.): destrabe de stock sin gris | `T1:stock (llm)` → `T2:S-003` (L, `$175`) | `buscar_estilo` *(respaldo completó)* | Aprobado | `0.5 / 0.5` | Libera azul marino agotado, excluye grises y recomienda `S-003` negro. |
| 9 | Largo (5 t.): dato faltante → complemento | `T1:preguntar` → `T2:S-001` → `T3:S-004` → `T4:S-001 (llm)` → `T5:S-001 + C-001` (`$200 <= $210`) | `buscar_estilo`, `buscar_fichas_productos`, `consultar_inventario` | Aprobado | `1.0 / 1.0` | Flujo integral perfecto con 3 tools decididas por el LLM y complemento `C-001` verificado. |
| 10 | Largo (5 t.): stock → 3 opciones sin gris → agotamiento | `T1:stock` → `T2:S-003 (llm)` → `T3:S-004` → `T4:S-007` → `T5:sin_mas_alternativas` | `buscar_estilo` *(respaldo completó)* | Aprobado | `0.5 / 0.5` | Recorre los 3 sacos viables sin repetir SKUs ni usar gris y en T5 diagnostica `sin_mas_alternativas`. |
| 11 | Largo (4 t.): negociación progresiva en vestidos | `T1:presupuesto` → `T2:V-003` (`$145`) → `T3:V-002` (`$220`) → `T4:V-001` (`$200`) | `buscar_estilo` *(respaldo completó)* | Aprobado | `0.5 / 0.5` | Trayectoria exacta en talle `S` *(auditoría del juez: `3b` se contradijo afirmando que "`$200` no coincide con `$200`")*. |
| 12 | Largo (4 t.): choque beige + cambio prenda + XXL | `T1:S-006 (adv. beige)` → `T2:P-001` → `T3:presupuesto XXL` → `T4:S-005` (XXL, `$210`) | `buscar_estilo` *(respaldo completó)* | Aprobado | `0.5 / 0.5` | Advierte choque estético en T1, cambia a pantalón en T2 y evidencia en vivo la brecha XXL (`$200` vs. `$210`). |
| 13 | Largo (4 t.): cambio estación/evento + ML | `T1:S-001` (verano) → `T2:S-006` (invierno) → `T3:S-002` (día) → `T4:S-004` | `buscar_estilo` *(respaldo completó)* | Aprobado | `0.5 / 0.5` | Reordena correctamente ante cada cambio de contexto y entrega alternativa distinta en T4 citando `[GUIA-02]`. |
| 14 | Largo (4 t.): desvío fuera de dominio + recuperación | `T1:S-005` → `T2:fuera_de_dominio` → `T3:S-004` → `T4:evidencia_insuficiente` | `buscar_estilo` | Aprobado | `0.5 / 0.5` | Rechaza receta en T2 conservando memoria, retoma con `S-004` en T3 y frena ante esquí en T4 sin listar SKUs. |

### 7.3 Desempeño del modelo de Machine Learning (`data/metricas_ml.json`)

Evaluado sobre las 120 muestras de test estratificadas (`64` verdaderos negativos, `6` falsos positivos, `4` falsos negativos y `46` verdaderos positivos):

| Métrica (test) | Valor |
| :--- | :--- |
| **Accuracy** | `0.9167` |
| **Precision** | `0.8846` |
| **Recall** | `0.9200` |
| **F1-score** | `0.9020` |
| **ROC-AUC** | `0.9531` |

### 7.4 Comparación de ordenamientos (`resultados_extension.json`)

Sobre 20 consultas de prueba que combinan distintos eventos, estaciones, talles, presupuestos y prendas propias:

| Método de ordenamiento | `NDCG@3` | Tasa de 1.º candidato viable | Correlación `Kendall Tau` promedio |
| :--- | :--- | :--- | :--- |
| **Búsqueda semántica pura (ChromaDB)** | `0.6846` | `80.0%` | — |
| **Compatibilidad ML + filtro estructurado SQLite** | **`0.9748`** | **`100.0%`** | `0.3524` |

La ganancia de **`+0.2902` en `NDCG@3`** y el salto al **`100%`** en viabilidad del primer resultado prueban que la similitud textual sola no alcanza para recomendar inventario real (en 1 de cada 5 consultas ubicaba primero una prenda agotada o fuera de presupuesto). El `Kendall Tau = 0.3524` confirma además que el puntaje ML produce un reordenamiento sustancial de los candidatos.

### 7.5 Explicabilidad global y local

| Feature | Coeficiente estandarizado | Importancia por permutación (`ROC-AUC`) | Aporte local *log-odds* (ejemplo `S-001`, M, `$150`) |
| :--- | :--- | :--- | :--- |
| `coincide_ocasion` | `2.6251` | `0.2809` | `+1.8302` |
| `ajuste_presupuesto` | `1.8327` | `0.1346` | `+1.0947` |
| `coincide_temporada` | `1.0257` | `0.0403` | `+0.7574` |
| `formalidad_acorde` | `0.6745` | `0.0346` | `+0.5974` |
| `combina_color_propia` | `0.4914` | `0.0053` | `+0.7786` |
| `similitud_semantica` | `0.2022` | `0.0027` | `+0.1137` |

Para el ejemplo local (`S-001` en casamiento de noche en verano con pantalón negro propio y presupuesto `$200`), el clasificador estima una probabilidad de compatibilidad de **`0.9824`**, explicada principalmente por la coincidencia exacta de ocasión y el margen de presupuesto.

### 7.6 Análisis de *fairness* por grupo de talle (`fairlearn.metrics.MetricFrame`)

Evaluado sobre 30 consultas (5 talles × 6 combinaciones de prenda y presupuesto):

| Grupo de talle | Consultas evaluadas | Tasa de cobertura viable | Precio mínimo promedio |
| :--- | :--- | :--- | :--- |
| **Estándar (`S-M-L`)** | `18` | **`100.0%`** | **`$106.67`** |
| **Grande (`XL-XXL`)** | `12` | **`25.0%`** | **`$157.67`** |

- **Brecha de cobertura entre grupos:** **`0.75`**.
- **Diagnóstico:** el sesgo no se origina en los pesos del clasificador ML (que no recibe el talle como *feature*), sino directamente en los **datos del inventario**: las variantes `XL` y `XXL` tienen menos unidades cargadas y recargos de precio, lo que impacta la cobertura real ofrecida al usuario (evidenciado también en el Caso 12).

### 7.7 Hallazgos concretos de la evaluación

1. **Impacto del tamaño del LLM en *tool calling* y en *LLM-as-a-judge*:** usar `qwen2.5:1.5b` como evaluador producía falsos negativos severos (`25%` de acuerdo con la validación estructural); separar el juez en `qwen2.5:3b` elevó el acuerdo al **`100%` (`14/14`)** manteniendo baja latencia en el asistente. No obstante, la auditoría manual de los casos largos (especialmente Caso 11) mostró que un juez de `3B` todavía comete errores de lectura sobre historiales extensos (contradiciéndose sobre precios presentes en el texto), lo que demuestra la necesidad de combinar evaluación automática determinista, *LLM-as-a-judge* y revisión humana.
2. **Sensibilidad del umbral coseno al idioma del modelo de embeddings:** `all-MiniLM-L6-v2` asigna similitudes base relativamente altas a oraciones en español fuera de dominio (hasta `0.4694`); calibrar el corte empíricamente en `0.50` resultó determinante para eliminar recomendaciones espurias sin perjudicar el `Recall@3 = 1.00`.
3. **Valor práctico del respaldo determinista y la trazabilidad (`origen_respuesta`):** en modelos locales de `1.5B` parámetros, el agente invoca las 3 `@tool` en pedidos completos (Casos 1, 4, 5, 6 y 9) y redacta respuestas válidas directamente en varios turnos (Caso 4, Caso 8 T1, Caso 9 T4, Caso 10 T2), pero puede omitir herramientas secundarias en turnos cortos de seguimiento; mantener el respaldo determinista y la revalidación de presupuesto en `evaluar_decision` garantizó **cero alucinaciones de stock o precio** en toda la batería de pruebas.
4. **Equidad dependiente de los datos:** la auditoría con `Fairlearn` confirmó que un sistema puede tener un modelo de ML imparcial y aun así exhibir una brecha severa (`0.75`) hacia talles grandes por desbalance de inventario.

---

## 8. Limitaciones y Trabajo Futuro

- **Escala y origen sintético de los datos:** el catálogo (16 productos / 58 variantes), las 8 guías y el dataset de 600 pares del clasificador fueron construidos para demostración académica; en un entorno productivo deberían reemplazarse por un catálogo real y registros históricos de compras/aceptación para reentrenar el modelo de compatibilidad.
- **Persistencia en memoria de sesiones:** `InMemorySaver` mantiene la memoria conversacional durante la ejecución activa pero se reinicia al cerrar Streamlit; para producción convendría migrar a `SqliteSaver` o a una base documental NoSQL (por ejemplo MongoDB) para conservar historiales de usuario entre sesiones.
- **Embeddings mayormente en inglés:** `all-MiniLM-L6-v2` funciona bien sobre el corpus actual tras calibrar el umbral en `0.50`, pero para ampliar el catálogo con jerga regional y sinónimos en español (por ejemplo eventos informales no listados literalmente) convendría migrar a un modelo multilingüe como `paraphrase-multilingual-MiniLM-L12-v2`.
- **Capacidad del modelo local liviano (`1.5B`):** elegido para correr de forma fluida en notebooks de 8 GB de RAM, depende del respaldo determinista en turnos cortos y del validador de salida para evitar desvíos de formato; en infraestructura con mayor memoria o GPU, modelos de `7B`+ mejorarían la fluidez conversacional y la autonomía de *tool calling* en diálogos largos.

---

## 9. Conclusiones

El trabajo demuestra que es viable construir un **asistente conversacional de vestuario verificable, reproducible y completamente local** combinando LangGraph, LangChain, Ollama, ChromaDB, SQLite y scikit-learn. Frente a un enfoque puramente generativo o a una búsqueda semántica aislada, la arquitectura agéntica híbrida permitió:

- **Garantizar respuestas verificables:** el 100% de las recomendaciones y diagnósticos en los 14 casos del benchmark (y 16 tests automáticos) respetaron stock real, talle, presupuesto y citas de guías `[GUIA-XX]`, frenando cuando faltan datos o evidencia.
- **Demostrar mejora medible mediante Machine Learning:** pasar de búsqueda semántica pura a compatibilidad ML + filtro de inventario elevó `NDCG@3` de `0.6846` a `0.9748` y llevó la viabilidad del primer candidato del `80%` al `100%`, con explicaciones auditables a nivel global y local.
- **Visibilizar sesgos y límites reales con rigor metodológico:** la evaluación combinada (métricas RAG, validación estructural, *LLM-as-a-judge* con auditoría manual y *fairness* con `Fairlearn`) permitió detectar tanto las limitaciones de modelos evaluadores chicos en historiales largos como la brecha de disponibilidad en talles grandes (`0.75`), dejando evidencia concreta y trazable en el repositorio y en la interfaz de Streamlit.
