# Informe del Trabajo Práctico: Asistente Conversacional de Vestuario (Tema 2)

**Diplomatura Universitaria en Inteligencia Artificial - Módulo 6**  
**Integrantes:** Juan Ignacio Sampedro, Clara Murillo y Juan Cruz Muñóz  
**Repositorio:** `https://github.com/ClaraMurillo/outfit-agent-rag`

---

## 1. Introducción

Para el siguiente trabajo práctico se seleccionó el Tema 2: Asistente conversacional para elegir un vestuario. Se desarrolló una prueba de concepto en Python basada en una arquitectura híbrida que combina modelos de lenguaje locales (LLMs), herramientas externas (tool calling), recuperación aumentada por búsqueda (Retrieval-Augmented Generation, RAG), consultas estructuradas sobre una base de datos relacional SQLite y un modelo de Machine Learning destinado a ordenar las alternativas según su grado de compatibilidad. Como extensión, también se incorporaron mecanismos de explicabilidad y un análisis de equidad (fairness) sobre los resultados obtenidos.

Cuando una persona necesita vestirse para un evento social o laboral, como un casamiento, una graduación, una cena formal, un cóctel o un cumpleaños, suele combinar prendas que ya posee con nuevas opciones disponibles en un comercio. En este proceso aparecen múltiples restricciones que deben considerarse simultáneamente: adecuación al tipo de evento, disponibilidad del talle requerido, existencia de stock y compatibilidad con el presupuesto del usuario. La verificación manual de todas estas condiciones puede resultar lenta y poco práctica, especialmente cuando el catálogo contiene numerosas alternativas.

Los usuarios objetivo de la aplicación son clientes de una tienda de indumentaria que prefieren interactuar mediante lenguaje natural y necesitan recibir recomendaciones concretas, verificables y fundamentadas, en lugar de sugerencias genéricas. En particular, se busca que cada recomendación pueda respaldarse con información real del catálogo, incluyendo código de producto, talle disponible, nivel de stock y precio.

El alcance funcional implementado incluye:

- Capturar, almacenar y reutilizar preferencias y restricciones a lo largo de conversaciones de múltiples turnos, incluyendo tipo de evento, estación del año, prenda buscada, complemento deseado, talle, presupuesto, colores preferidos o descartados, prendas propias y productos previamente sugeridos.

- Recuperar conocimiento especializado mediante RAG a partir de guías de estilo identificadas como GUIA-01 a GUIA-08 y fichas descriptivas de productos almacenadas en ChromaDB, aplicando además un umbral mínimo de similitud para detectar situaciones en las que no existe evidencia suficiente para justificar una recomendación.

- Consultar la disponibilidad real de los productos en una base de datos SQLite para verificar stock, talle y precio, identificando automáticamente cuál es la restricción que impide encontrar una alternativa válida cuando no existe ninguna combinación que satisfaga todas las condiciones planteadas por el usuario.

- Ordenar los productos viables mediante un clasificador de compatibilidad basado en Logistic Regression, comparar dicho ordenamiento con el obtenido mediante recuperación semántica pura, analizar la influencia de las variables utilizadas por el modelo y evaluar posibles diferencias en el comportamiento del sistema entre distintos grupos de talles.

---

## 2. Arquitectura y decisiones de implementación

En una primera versión del proyecto se evaluó un loop ReAct libre sobre un modelo de lenguaje local de pequeño tamaño. Durante las evaluaciones se observaron diversos comportamientos no deseados. Por ejemplo, ante una consulta relacionada con indumentaria para actividades de nieve, el sistema recomendaba sacos de fiesta; cuando el usuario no especificaba talle ni presupuesto, tendía a listar gran parte del catálogo sin solicitar la información faltante; y, en algunos casos, generaba precios o monedas inexistentes en los datos disponibles. Estos resultados evidenciaron dificultades para garantizar el cumplimiento de reglas de negocio y para validar adecuadamente la información antes de generar una recomendación.

A partir de estas observaciones, y tomando como referencia la escala de agencia estudiada durante la cursada, se reemplazó el enfoque inicial por un grafo híbrido con estado y ToolNode en LangGraph. En lugar de delegar todas las decisiones en un modelo local liviano, se distribuyeron las responsabilidades entre distintos componentes del sistema. El LLM se encarga de interpretar consultas en lenguaje natural, invocar herramientas y redactar respuestas, mientras que el grafo y las validaciones implementadas en Python garantizan el cumplimiento de las restricciones de negocio, evitando recomendaciones sin evidencia suficiente, precios inventados o sugerencias incompatibles con el stock y el presupuesto disponibles.

### Rol de cada herramienta y librería

| Componente | Tecnología usada | Qué resuelve en el proyecto |
| :--- | :--- | :--- |
| Orquestación y memoria | `LangGraph` (`StateGraph`, `ToolNode`, `InMemorySaver`) | Controla las transiciones entre nodos, ejecuta las `@tool` que invoca el LLM y guarda el estado de cada conversación por `thread_id`. |
| LLM local | `LangChain` + `langchain-ollama` (`Ollama`) | Conecta `qwen2.5:1.5b` para el asistente (pensado para correr en notebooks de 8 GB de RAM) y `qwen2.5:3b` como evaluador en `evaluacion.py`. Se usa `with_structured_output` con Pydantic y `bind_tools`. |
| Búsqueda semántica (RAG) | `ChromaDB` + `HuggingFaceEmbeddings` (`all-MiniLM-L6-v2`) | Indexa y consulta por similitud coseno las colecciones `guias_estilo` y `fichas_productos`. |
| Inventario estructurado | `SQLite` (`sqlite3`) | Guarda en `data/catalogo.db` las 58 variantes exactas por talle, precio y stock. |
| Machine Learning y equidad | `scikit-learn` + `Fairlearn` | Entrena `LogisticRegression` con `StandardScaler`, calcula importancia global/local y mide disparidades por grupo de talle con `MetricFrame`. |
| Interfaz web | `Streamlit` | Presenta el chat y tres pestañas de inspección (recomendación verificable, ranking/explicabilidad/*fairness* y estado JSON). |
| Pruebas y validación | `pytest`, `evaluacion.py`, `analisis_extension.py` | Corre 17 tests automáticos, 14 casos conversacionales con juez LLM y 20 escenarios de ranking. |

Se descartó el uso de **`DeepAgents`** porque el flujo de asesoramiento sobre un catálogo cerrado tiene pasos bien definidos (extraer datos, consultar guías/fichas, verificar SQLite, puntuar con ML y validar la respuesta). No se requiere planificación abierta de subtareas ni delegación entre subagentes autónomos, que sobre modelos locales de 1.5B–3B solo agregarían tiempo de respuesta e inestabilidad.

### Diagrama de flujo del grafo

```mermaid
flowchart TD
    U[Mensaje del usuario] --> E[extraer: Preferencias, Prendas propias, Colores a evitar y Memoria]
    E --> R1{enrutar_inicio}
    R1 -->|Tema ajeno| FD[fuera_de_dominio: Rechaza sin borrar la memoria]
    R1 -->|En dominio| AT[agente_tools: LLM con bind_tools y tools_pendientes]
    AT -->|Invoca tool_calls| T[tools: ToolNode ejecuta @tools]
    T -->|Faltan tools| AT
    AT -->|Sin tool_calls| EV[evaluar_decision: Reutiliza ToolMessages + umbral RAG + SQLite + score ML]
    T -->|Tools completas| EV
    EV --> GR[generar_respuesta: Redaccion LLM + validacion de salida o respaldo]
    FD --> FIN((Fin del turno))
    GR --> FIN
```

### Decisiones del agente y división entre LLM y controles en Python

Durante una conversación, el flujo puede seguir seis caminos distintos según lo que ocurra en el turno:
1. **`fuera_de_dominio`:** Interrumpe el procesamiento de consultas ajenas al ámbito del vestuario (por ejemplo una receta) manteniendo guardadas las preferencias de los turnos anteriores.
2. **`evidencia_insuficiente`:** Corta antes de tocar SQLite si la similitud coseno del RAG queda debajo de `0.50` o si la actividad no forma parte del catálogo (como esquiar).
3. **`preguntar_datos`:** Solicita únicamente los datos obligatorios que falten (tipo de evento, prenda, talle o presupuesto) sin sugerir productos.
4. **`sin_viables`:** Cuando ninguna alternativa cumple todas las condiciones, identifica la causa exacta (`stock`, `presupuesto`, `sin_mas_en_color`, `sin_mas_alternativas`, `color_descartado` o `stock_talle`), presenta alternativas reales, si las hay y pregunta qué cambio aceptaría el usuario.
5. **`recomendar`:** Selecciona el candidato viable con el mayor puntaje ML, informa si descartó una opción agotada, incorpora un complemento si el usuario solicitó dos prendas dentro del presupuesto y advierte cuando una prenda propia no resulta adecuada para la ocasión (por ejemplo pantalón beige en un casamiento de noche).
6. **Control de la respuesta (`origen_respuesta`):** Revisa el texto generado por el LLM; si cumple todas las reglas, se utiliza directamente (`llm`), y si intenta inventar códigos, precios, colores o monedas se recurre a una plantilla construida con los datos verificados (`respaldo_determinista`).

| Parte del proceso | Qué hace el LLM (`Ollama`) | Qué controla LangGraph / Python |
| :--- | :--- | :--- |
| Extracción | Completa el esquema Pydantic (`PedidoExtraido`) cuando el mensaje tiene redacción abierta. | Normaliza talles, montos, prendas propias, colores negados, respuestas cortas en turno 2 y lista `excluidos`. |
| Herramientas | Decide llamadas y argumentos sobre las `@tool` (`buscar_estilo`, `buscar_fichas_productos`, `consultar_inventario`) vía `ToolNode`. | Parsea los `ToolMessage`, vuelve a validar el presupuesto real contra SQLite y completa consultas si el modelo 1.5B omite alguna tool en turnos cortos. |
| Salida y evaluación | Redacta la respuesta al cliente (`qwen2.5:1.5b`) y evalúa casos en `evaluacion.py` (`qwen2.5:3b`). | Valida códigos, talle, precio, moneda y citas `[GUIA-XX]` en `_validar_salida_rigurosa`, y registra `tools_decididas_llm` y `origen_respuesta`. |

---

## 3. Desarrollo técnico de los módulos

### 3.1 Datos y preparación reproducible (`init_db.py`)

La generación de datos utiliza una semilla fija (`seed=42`) al ejecutar `python init_db.py`. El script elimina y crea nuevamente las tablas y los índices, lo que garantiza que las ejecuciones sucesivas produzcan los mismos resultados y evita la duplicación de registros o documentos.

En **SQLite (`data/catalogo.db`)** se almacena una tabla denominada `inventario`, que contiene **16 productos** (7 sacos, 2 camisas, 2 pantalones, 3 vestidos, 1 calzado y 1 corbata), distribuidos en **58 variantes por talle** (`S` a `XXL`). Cada fila incluye `id_producto`, `nombre`, `tipo`, `color`, `material`, `temporada`, `formalidad` (de 1 a 5), `ocasiones`, `talle`, `precio` y `stock`. Se incorporaron deliberadamente casos sin stock (por ejemplo `S-001` agotado en `L` y `XL`) y menor stock con recargo en `XL`/`XXL` para poder probar bloqueos reales y el análisis de equidad.

En **ChromaDB (`data/chroma_db`)** se crean dos colecciones independientes con distancia coseno: `guias_estilo` (8 guías `GUIA-01` a `GUIA-08` sin códigos de producto pegados adentro) y `fichas_productos` (16 fichas descriptivas con metadatos). La memoria conversacional se gestiona mediante `InMemorySaver`, indexado por `thread_id`. No se incorporó una base NoSQL adicional, dado que SQLite permite administrar el inventario relacional y `InMemorySaver` resulta suficiente para las sesiones de prueba.

### 3.2 Recuperación semántica y umbral del RAG (`tools.py`)

Se utilizan embeddings de HuggingFace (`all-MiniLM-L6-v2`) con carga diferida (`@lru_cache`). La distancia coseno obtenida se transforma en una medida de similitud mediante la expresión `1 - dist`.

Durante las pruebas de `all-MiniLM-L6-v2` con consultas en español, se observó que, debido a que el modelo fue entrenado principalmente en inglés, devuelve valores de similitud relativamente elevados incluso para consultas ajenas al dominio: consultas como esquí, fútbol o cocina llegaban hasta **`0.4694`**, mientras que las consultas válidas de eventos empezaban en **`0.5206`**. A partir de estos resultados, se estableció `RAG_MIN_SIMILARITY=0.50` en `recuperar_guias`. Para las fichas de producto (`buscar_fichas_productos`), se aplica un filtro por el metadato `tipo` con `k=10`, de modo que se recuperen los 7 sacos y todas las prendas de cada categoría.

### 3.3 Tools, revalidación de SQLite y memoria multi-turno (`agent.py`)

El grafo define tres `@tool` (`buscar_estilo`, `buscar_fichas_productos` y `consultar_inventario`). Cuando `ToolNode` las ejecuta, `nodo_evaluar_decision` lee el texto de cada `ToolMessage` y vuelve a calcular `viable` y `estado` usando el presupuesto guardado en `preferencias`. Ese paso evita que, si el modelo de menor tamaño invoca `consultar_inventario` sin especificar `presupuesto_maximo`, se incluya una prenda cuyo precio supere el límite establecido por el cliente.

Para gestionar conversaciones de múltiples turnos, se contemplaron distintos escenarios identificados durante las pruebas de la aplicación:
- Si el turno anterior fue `preguntar_datos`, el extractor entra en modo `esperando_datos=True` y entiende respuestas cortas como `"Casamiento de noche en verano, saco, M, 200"` sin exigir la palabra `"talle"` ni el signo `"$"`.
- Cuando el usuario solicita `"otra alternativa distinta"`, el SKU recomendado en ese turno se incorpora a `excluidos` para evitar que vuelva a aparecer. En cambio, si modifica la prenda, el talle o el color preferido, se limpia `excluidos`.
- Si fija un color que solo tiene un producto en el catálogo (como `S-004` en verde oscuro) y pide otra alternativa, `_diagnosticar_restriccion` devuelve `sin_mas_en_color`, aclara que ya mostró la única opción de ese color y ofrece alternativas viables en otros colores dentro del mismo presupuesto.
- En `_validar_salida_rigurosa` se filtran las menciones a euros/dólares, términos técnicos (`json`, `el usuario`, nombres de claves), SKUs o guías que no salieron en el turno, números ajenos a los datos verificados y colores inventados.

### 3.4 Modelo de Machine Learning, explicabilidad y fairness (`modelo_ml.py` y `analisis_extension.py`)

En `modelo_ml.py` se genera un conjunto de datos sintético de 600 pares consulta–producto (`data/entrenamiento_compatibilidad.csv`), se dividió en una proporción estratificada de 80/20 (`480` entrenamiento / `120` test) y entrenamos un `Pipeline` de `StandardScaler` + `LogisticRegression` con 6 variables: `coincide_ocasion`, `coincide_temporada`, `combina_color_propia`, `formalidad_acorde`, `ajuste_presupuesto` y `similitud_semantica`.

Además del puntaje de compatibilidad (`compat_score`), calculamos dos niveles de explicabilidad: global (coeficientes estandarizados e importancia por permutación sobre `ROC-AUC`) y local (aporte *log-odds* `z_i * coef_i` para la prenda recomendada en cada consulta). En `analisis_extension.py` comparamos sobre 20 escenarios el ranking por similitud semántica sola contra el ranking ML + stock (`NDCG@3`, tasa de primer candidato viable y `Kendall Tau`), y medimos con `fairlearn.metrics.MetricFrame` la tasa de cobertura y precio mínimo entre talles estándar (`S-M-L`) y talles grandes (`XL-XXL`).

---

## 4. Forma de uso e interfaz

### 4.1 Instalación y ejecución desde una copia limpia

Se necesita Python `3.12` (fijado en `.python-version`) y Ollama corriendo localmente en `http://localhost:11434`. En `.env.example` se configura `OLLAMA_MODEL=qwen2.5:1.5b` para el asistente y `OLLAMA_JUDGE_MODEL=qwen2.5:3b` para el juez.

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

La aplicación se abre en `http://localhost:8501`. Si se inicia Streamlit sin haber ejecutado `python init_db.py` o con Ollama apagado, la interfaz muestra un aviso claro (`st.error` o `st.warning`) en lugar de romperse con un traceback.

### 4.2 Qué muestra cada pestaña de Streamlit (`app.py`)

En la **barra lateral** se presenta, actualizado en tiempo real, el contexto que conserva el agente (`Evento`, `Estacion`, `Prenda buscada`, `Talle`, `Presupuesto`, `Color pedido`, `Colores descartados` y `Prendas propias`), un botón para iniciar una nueva conversación y cinco accesos a casos de prueba rápida.

El área principal de la interfaz se organiza en cuatro pestañas:
- **Chat:** Conversación multi-turno con botones de seguimiento sugerido según el último resultado.
- **Recomendación Verificable:** Tarjetas visuales que diferencian prendas del `CATALOGO` (borde sólido con ID, talle, stock y precio) de prendas `TUYO` (borde punteado, `$0`), barra de consumo del presupuesto, tabla comparativa contra la siguiente opción viable o descartada, y un desplegable con la consulta SQL y las guías `[GUIA-XX]` citadas. Cuando se detecta un bloqueo, se presenta una tabla con el estado de cada prenda para el talle solicitado.
- **Ranking, Explicabilidad y Fairness:** Resumen del pipeline ejecutado en ese turno, diagrama *slopegraph* comparando similitud semántica contra ML + stock, gráfico de barras con los aportes locales (*log-odds*), benchmark global `NDCG@3`, importancia de features y tabla de *fairness* por talle.
- **Estado { }:** JSON completo del estado del grafo (`thread_id`, `accion`, `origen_respuesta`, `llm_disponible`, `tools_decididas_por_llm`, `tools_ejecutadas`, `preferencias`, `recomendacion` y `bloqueo`).

Para ejecutar nuevamente el conjunto de pruebas desde la consola, se utilizan los siguientes comandos:

```powershell
pytest -v
python analisis_extension.py
python evaluacion.py
```

---
## 5. Tests y casos de evaluación planteados

La validación se organizó en dos bloques complementarios: **17 tests rápidos con `pytest`** (para verificar la lógica y evitar regresiones al modificar código) y un **benchmark de 14 casos en `evaluacion.py`** corrido sobre Ollama con un evaluador *LLM-as-a-judge*. Todos los archivos de evidencia quedaron guardados en el repositorio (`tests/test_sistema.py`, `evaluacion.py`, `resultados_evaluacion.json`, `analisis_extension.py`, `resultados_extension.json` y `data/metricas_ml.json`).

### 5.1 Suite de 17 tests automáticos (`tests/test_sistema.py`)

Estas pruebas se ejecutan sin depender de Ollama y tienen una duración aproximada de 15 a 25 segundos (`pytest -v`):

| Área probada | Tests incluidos | Qué comprueban |
| :--- | :--- | :--- |
| RAG, umbral y concurrencia | `test_umbral_rag_filtra_consulta_esqui`, `test_rag_recupera_guia_casamiento_noche`, `test_buscar_fichas_productos_cubre_todos_los_sacos`, `test_tools_rag_son_seguras_en_llamadas_paralelas_en_frio` | Filtran consultas fuera de tema (`< 0.50`), recuperan `GUIA-01`/`GUIA-04` (`>= 0.50`), verifican que `buscar_fichas_productos` (`k=10`) cubra los 7 sacos (`S-001`..`S-007`) y comprueban la inicialización concurrente segura de ChromaDB ante llamadas paralelas de `ToolNode` (`threading.RLock`). |
| SQLite y presupuesto | `test_sqlite_distingue_agotado_y_viable`, `test_revalidacion_presupuesto_al_reutilizar_tool_inventario` | Distinguen `S-001` agotado en `L` vs. viable en `M`, y comprueban que `nodo_evaluar_decision` recalcula el presupuesto real (`$100`) aunque un `ToolMessage` haya venido con `presupuesto_maximo=0`. |
| Modelo ML | `test_modelo_ml_asigna_mayor_puntaje_a_opcion_compatible` | Verifican que `S-001` (noche formal) saque mayor `compat_score` que `S-007` (beige informal) y devuelva los aportes por variable. |
| Extracción y texto de guías | `test_normalizador_extrae_prenda_propia_talle_y_presupuesto`, `test_normalizador_detecta_negacion_color_y_liberacion`, `test_normalizador_multiples_prendas_y_variantes_talle_presupuesto`, `test_normalizador_respuestas_cortas_en_turno_2`, `test_advertencia_choque_prenda_propia_beige_de_noche`, `test_extracto_guia_omite_solo_titulo_y_conserva_explicacion` | Prueban prendas propias múltiples con colores compuestos (`pantalon azul marino`), variantes de talle (`en L`, `uso M`) y presupuesto (`no mas de 180`, `200.0`, `tengo 180`), respuestas cortas en turno 2, negación/liberación de color, advertencia por pantalón beige de noche y recorte correcto del cuerpo de las guías. |
| Validador y bloqueos | `test_validador_rechaza_euros_y_colores_inventados`, `test_diagnosticar_restriccion_alternativas_agotadas_y_color_descartado` | Rechazan euros, colores inventados, menciones `"del JSON"` y tercera persona (`"El usuario..."`), y verifican los diagnósticos `sin_mas_alternativas` y `color_descartado`. |
| Flujos multi-turno completos | `test_flujos_conversacion_larga_casos_9_a_14`, `test_otra_alternativa_con_color_unico_informa_sin_mas_en_color` | Corren los 6 escenarios largos (26 turnos en total) chequeando acciones y SKUs turno por turno, más el caso donde el usuario pide otra alternativa teniendo fijado un color con un solo producto (`S-004` verde oscuro → `sin_mas_en_color` → destrabe a `S-001`). |

### 5.2 Benchmark de 14 casos y juez LLM (`evaluacion.py`)

Si bien el enunciado establecía un mínimo de cinco casos, se definieron **14 escenarios** para probar tanto situaciones puntuales como conversaciones sostenidas:
- **Casos 1 a 5 (base):** típico con prenda propia (`1`), dato faltante (`2`), evidencia insuficiente al pedir ropa de esquí (`3`), stock agotado en talle `L` para `S-001` (`4`) y presupuesto insuficiente en vestido negro `V-001` (`5`).
- **Casos 6 a 8 (2 turnos):** cambio de color y baja de presupuesto (`6`), pedido de alternativa en `L` descartando `S-001` agotado (`7`) y destrabe de stock negando el color gris (`8`).
- **Casos 9 a 14 (4 a 5 turnos):** dato faltante hasta conjunto con complemento (`9`), stock agotado recorriendo 3 opciones sin gris hasta `sin_mas_alternativas` (`10`), negociación de presupuesto en vestidos en dos escalones (`11`), choque estético por pantalón beige + cambio de prenda + brecha en talle `XXL` (`12`), cambio de verano a invierno y luego a casamiento de día reordenando con ML (`13`), e interrupción con receta fuera de dominio recuperando luego el hilo y cerrando con esquí (`14`).

Cada caso se somete a dos instancias de evaluación:
1. **Validación estructural en Python:** controla acción ejecutada, ausencia de monedas ajenas, uso de tools, ausencia de SKUs cuando corresponde frenar, stock mayor a 0, respeto de talle y presupuesto, cita `[GUIA-XX]` válida, distinción de prenda propia, no repetición de SKU y coincidencia de acciones/SKUs en cada turno intermedio.
2. **Juez LLM (`qwen2.5:3b`, `temperature=0`, salida JSON):** evalúa `fidelidad` y `accion_adecuada` con puntajes `1.0` (`cumple`), `0.5` (`parcial`) o `0.0` (`incumple`) y escribe una justificación breve. El prompt exacto del juez queda guardado en `resultados_evaluacion.json`.

---
## 6. Desarrollo de una conversación completa con capturas (Caso 9)

Se seleccionó el **Caso 9 (5 turnos)** porque permite recorrer casi todo el sistema en una única conversación: dato faltante, respuesta corta en turno 2, incorporación de prenda propia, preferencia de color, recorte de presupuesto liberando color, conjunto con complemento (`saco y camisa`), ejecución de las 3 tools por parte del LLM y reordenamiento ML.

### Turno 1: dato faltante

El usuario envía *"Tengo una fiesta el sabado, ¿que me recomendas?"*. Como el tipo de fiesta es ambiguo y faltan prenda, talle y presupuesto, el agente frena en `preguntar_datos` y pide esos cuatro datos sin recomendar productos.

![Turno 1 en Streamlit: pedido incompleto y respuesta de preguntar_datos](docs/capturas/01_chat_turno1_dato_faltante.png)

### Turnos 2 a 5: completitud, prenda propia, cambios de presupuesto y complemento

- **Turno 2:** *"Casamiento de noche en verano, saco, M, 200"*. El agente interpreta la respuesta corta y recomienda **`S-001`** (Saco sastrero azul marino, lana tropical, talle `M`, 5 u., `$150`, sobran `$50`) citando `[GUIA-01]` y `[GUIA-02]`.
- **Turno 3:** *"Te aclaro que ya tengo un pantalon negro y prefiero algo en verde oscuro."* Conservando evento, verano, talle `M` y presupuesto `$200`, suma `pantalon negro` como prenda propia y cambia a **`S-004`** (Saco mezcla lino verde oscuro, talle `M`, 3 u., `$160`) citando `[GUIA-04]`.
- **Turno 4:** *"Baje el presupuesto a 150, acepto otro color."* Libera `verde oscuro`, descarta `S-004` por precio (`$160 > $150`) y propone **`S-001`** a `$150` manteniendo el pantalón negro propio.
- **Turno 5:** *"Subo el presupuesto a 210 y quiero llevar el saco y una camisa."* Mantiene **`S-001`** (`$150`) como prenda principal y con los `$60` restantes selecciona por ML **`C-001`** (Camisa popelina blanca, talle `M`, 10 u., `$50`), cerrando en **`$200`** dentro de **`$210`** (`$10` de margen).

![Conversación completa de 5 turnos del Caso 9 y barra lateral actualizada](docs/capturas/02_chat_conversacion_5_turnos.png)

### Inspección de la pestaña Recomendación Verificable

Esta vista permite distinguir las dos compras del catálogo (`S-001` y `C-001`) de la prenda propia (`Pantalon negro`, `$0`), junto con la barra de presupuesto (`$200` de `$210`), la tabla comparativa contra `S-003` (`0.9774` vs. `0.9521`), la consulta SQL aplicada sobre `inventario` y el texto completo de `[GUIA-04]` (`similitud 0.7073`).

![Pestaña Recomendación Verificable con tarjetas, presupuesto, comparación, SQL y guía](docs/capturas/03_recomendacion_verificable.png)

### Inspección de la pestaña Ranking, Explicabilidad y Fairness

En la parte superior se indica que, para esta consulta, el LLM decidió e invocó las tres `@tool` (`buscar_estilo`, `buscar_fichas_productos`, `consultar_inventario`). El *slopegraph* central permite observar por qué la recuperación mediante RAG, por sí sola, no resultaba suficiente: por similitud textual pura, `S-002` (gris claro informal) aparecía 1.º (`0.54`), `S-006` (bordó de invierno a `$220`, fuera de presupuesto) aparecía 2.º (`0.51`) y `S-001` quedaba **7.º (`0.40`)**. Al combinar el clasificador ML con SQLite, **`S-001` asciende al 1.º puesto (`0.98`)** empujado sobre todo por `coincide_ocasion` (`+1.83`) y `ajuste_presupuesto` (`+1.14`), mientras que `S-006` desciende al último lugar, señalado en rojo punteado (`excede_presupuesto`). En la parte inferior se presentan el benchmark global `NDCG@3` y la tabla de *fairness* por talle.

![Pestaña Ranking, Explicabilidad y Fairness con pipeline, slopegraph, aportes locales y MetricFrame](docs/capturas/04_ranking_explicabilidad_fairness.png)

### Inspección del Estado { } del grafo

La cuarta pestaña presenta el diccionario de estado que conserva LangGraph: `thread_id`, `accion`, `origen_respuesta`, `llm_disponible`, `tools_decididas_por_llm`, `tools_ejecutadas`, `preferencias`, `prendas_propias`, y el detalle completo de `recomendacion` con las `features_ml` y `aportes_ml` de `S-001` y el complemento `C-001`.

![Pestaña Estado del grafo en JSON](docs/capturas/05_estado_grafo.png)

---

## 7. Análisis de resultados y hallazgos

### 7.1 Métricas de recuperación RAG

Sobre 8 consultas de guías y 3 consultas fuera de dominio:
- **`Recall@3 = 1.0000`** (en las 8 consultas la guía correcta salió entre las 3 recuperadas).
- **`MRR@3 = 0.9375`** (en 7 de 8 consultas apareció primera y en 1 segunda).
- **Similitud coseno:** mínima dentro del dominio = **`0.5206`**; máxima fuera de dominio = **`0.4694`**. Eso confirmó que el corte en `0.50` separa bien ambos grupos.

### 7.2 Resultados del benchmark de 14 casos (`resultados_evaluacion.json`)

- **`pytest -v`:** **`17 / 17` aprobados**.
- **Validación estructural:** **`14 / 14` aprobados (`100%`)**.
- **Acuerdo juez `qwen2.5:3b` vs. estructural:** **`100%` (`14 / 14` aprobados)**.

| Caso | Escenario | Traza / Acción final | Tools decididas por LLM (turno final) | Estructural | Juez (Fid. / Acc.) | Revisión manual |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| 1 | Típico con pantalón negro propio | `recomendar` (`S-001`, M, `$150`) | `buscar_estilo`, `buscar_fichas_productos`, `consultar_inventario` | Aprobado | `1.0 / 1.0` | Separa prenda propia, verifica 5 u., explica criterio y cita `[GUIA-04]` y `[GUIA-01]`. |
| 2 | Dato faltante (*"fiesta el sábado"*) | `preguntar_datos` | `buscar_estilo` | Aprobado | `1.0 / 1.0` | Pide evento, prenda, talle y presupuesto sin listar SKUs. |
| 3 | Evidencia insuficiente (esquiar) | `evidencia_insuficiente` | `buscar_estilo` | Aprobado | `1.0 / 1.0` | Frena la recomendación y aclara qué cubre el catálogo. |
| 4 | Stock agotado (`S-001` talle L) | `sin_viables` (`stock`, origen `llm`) | `buscar_estilo`, `buscar_fichas_productos`, `consultar_inventario` | Aprobado | `1.0 / 1.0` | Redactado directo por `1.5b`: informa stock 0 en `L`, ofrece `S-003` (`$175`) y `S-005` (`$130`) y repregunta. |
| 5 | Presupuesto insuficiente (`V-001` S con `$100`) | `sin_viables` (`presupuesto`) | `buscar_estilo`, `buscar_fichas_productos`, `consultar_inventario` | Aprobado | `1.0 / 1.0` | Identifica el freno (`$100` vs. `V-001` `$200` y `V-003` `$145`) y pregunta si sube el tope. |
| 6 | Multi-turno (2 t.): verde oscuro y baja a `$170` | `recomendar` (`S-004`, M, `$160`) | `buscar_estilo`, `buscar_fichas_productos`, `consultar_inventario` | Aprobado | `0.5 / 1.0` | Conserva evento, talle `M` y pantalón negro del turno 1, respeta `$170` y cita `[GUIA-04]`. |
| 7 | Multi-turno (2 t.): otra alternativa en L | `recomendar` (`S-005`, L, `$130`) | `buscar_estilo` *(respaldo completó)* | Aprobado | `0.5 / 0.5` | Excluye SKU del turno 1 y propone `S-005` (`$130 <= $200`) citando `[GUIA-04]` y `[GUIA-01]`. |
| 8 | Multi-turno (2 t.): destrabe de stock sin gris | `T1:stock (llm)` → `T2:S-003` (L, `$175`) | `buscar_estilo` *(respaldo completó)* | Aprobado | `0.5 / 0.5` | Libera azul marino agotado, excluye grises y recomienda `S-003` negro. |
| 9 | Largo (5 t.): dato faltante → complemento | `T1:preguntar` → `T2:S-001` → `T3:S-004` → `T4:S-001 (llm)` → `T5:S-001 + C-001` (`$200 <= $210`) | `buscar_estilo`, `buscar_fichas_productos`, `consultar_inventario` | Aprobado | `1.0 / 1.0` | Flujo completo con las 3 tools decididas por el LLM y complemento `C-001` verificado. |
| 10 | Largo (5 t.): stock → 3 opciones sin gris → agotamiento | `T1:stock` → `T2:S-003 (llm)` → `T3:S-004` → `T4:S-007` → `T5:sin_mas_alternativas` | `buscar_estilo` *(respaldo completó)* | Aprobado | `0.5 / 0.5` | Recorre los 3 sacos viables sin repetir códigos SKU ni usar gris y en T5 diagnostica `sin_mas_alternativas`. |
| 11 | Largo (4 t.): negociación en vestidos | `T1:presupuesto` → `T2:V-003` (`$145`) → `T3:V-002` (`$220`) → `T4:V-001` (`$200`) | `buscar_estilo` *(respaldo completó)* | Aprobado | `0.5 / 0.5` | Cumple toda la secuencia en `S` *(en revisión manual vimos que el juez `3b` se contradijo diciendo que "`$200` no coincide con `$200`")*. |
| 12 | Largo (4 t.): choque beige + cambio prenda + XXL | `T1:S-006 (adv. beige)` → `T2:P-001` → `T3:presupuesto XXL` → `T4:S-005` (XXL, `$210`) | `buscar_estilo` *(respaldo completó)* | Aprobado | `0.5 / 0.5` | Advierte el choque estético en T1, cambia a pantalón en T2 y muestra en vivo la brecha XXL (`$200` vs. `$210`). |
| 13 | Largo (4 t.): cambio estación/evento + ML | `T1:S-001` (verano) → `T2:S-006` (invierno) → `T3:S-002` (día) → `T4:S-004` | `buscar_estilo` *(respaldo completó)* | Aprobado | `0.5 / 0.5` | Reordena en cada cambio de contexto y entrega otra opción en T4 citando `[GUIA-02]`. |
| 14 | Largo (4 t.): desvío fuera de dominio + recuperación | `T1:S-005` → `T2:fuera_de_dominio` → `T3:S-004` → `T4:evidencia_insuficiente` | `buscar_estilo` | Aprobado | `0.5 / 0.5` | Rechaza la receta en T2 sin perder memoria, retoma con `S-004` en T3 y frena ante esquí en T4. |

### 7.3 Métricas del modelo de ML (`data/metricas_ml.json`)

Sobre los 120 pares de test (`64` verdaderos negativos, `6` falsos positivos, `4` falsos negativos y `46` verdaderos positivos):

| Métrica en test | Resultado |
| :--- | :--- |
| Accuracy | `0.9167` |
| Precision | `0.8846` |
| Recall | `0.9200` |
| F1-score | `0.9020` |
| ROC-AUC | `0.9531` |

### 7.4 Comparación de rankings sobre 20 consultas (`resultados_extension.json`)

| Estrategia de ordenamiento | `NDCG@3` | 1.º candidato viable | `Kendall Tau` promedio |
| :--- | :--- | :--- | :--- |
| Búsqueda semántica pura (ChromaDB) | `0.6846` | `80.0%` | — |
| Compatibilidad ML + filtro SQLite | **`0.9748`** | **`100.0%`** | `0.3524` |

El ordenamiento basado exclusivamente en la similitud textual ubicó un producto agotado o fuera de presupuesto en primer lugar en el 20% de las consultas. Al incorporar el filtro de inventario y el puntaje del modelo de Machine Learning, `NDCG@3` subió de `0.6846` a `0.9748` y el 100% de las consultas tuvo una primera opción realmente comprable. El `Kendall Tau = 0.3524` confirma que el orden cambia de manera marcada frente al RAG puro.

### 7.5 Explicabilidad global y local

| Variable | Coeficiente estandarizado | Importancia por permutación (`ROC-AUC`) | Aporte local *log-odds* (`S-001`, M, `$150`) |
| :--- | :--- | :--- | :--- |
| `coincide_ocasion` | `2.6251` | `0.2809` | `+1.8302` |
| `ajuste_presupuesto` | `1.8327` | `0.1346` | `+1.0947` |
| `coincide_temporada` | `1.0257` | `0.0403` | `+0.7574` |
| `formalidad_acorde` | `0.6745` | `0.0346` | `+0.5974` |
| `combina_color_propia` | `0.4914` | `0.0053` | `+0.7786` |
| `similitud_semantica` | `0.2022` | `0.0027` | `+0.1137` |

En el caso analizado (`S-001` para casamiento de noche en verano con pantalón negro y presupuesto `$200`), el modelo calcula una probabilidad de **`0.9824`**, explicada principalmente por la coincidencia de ocasión y el ajuste al presupuesto.

### 7.6 Análisis de *fairness* por grupo de talle (`fairlearn`)

Sobre 30 combinaciones de talle, prenda y presupuesto:

| Grupo de talle | Consultas | Cobertura con opción viable | Precio mínimo promedio |
| :--- | :--- | :--- | :--- |
| Estándar (`S-M-L`) | `18` | **`100.0%`** | **`$106.67`** |
| Grande (`XL-XXL`) | `12` | **`25.0%`** | **`$157.67`** |

La brecha entre ambos grupos es de **`0.75`**. La diferencia observada no se origina en el clasificador de Machine Learning (el talle ni siquiera entra como variable del modelo), sino directamente del inventario cargado: en `XL` y `XXL` hay menos variantes con stock y precios más altos.

### 7.7 Hallazgos concretos de la evaluación

1. **Separación entre asistente (`1.5b`) y juez (`3b`) + revisión manual:** en una primera instancia se evaluó utilizar `qwen2.5:1.5b` también como juez y dio muchos falsos negativos (`25%` de acuerdo con los chequeos estructurales). La utilización de `qwen2.5:3b` como juez incrementó el nivel de acuerdo al `100%` (`14/14`) sin sobrecargar la RAM del asistente. Aun así, al revisar manualmente las conversaciones de 4 y 5 turnos vimos que el juez de 3B bajó varios puntajes a `0.5` con errores de lectura (en el Caso 11 dijo que `$200` no coincidía con `$200`). Este resultado pone de manifiesto la conveniencia de combinar chequeos automáticos deterministas, juez LLM y revisión humana.
2. **Calibración empírica del umbral RAG:** la medición de las similitudes obtenidas de `all-MiniLM-L6-v2` en español (`0.5206` dentro de dominio vs. `0.4694` fuera) permitió evitar la recomendación de prendas de fiesta para actividades ajenas como esquiar o una despedida de soltero sin perder recall en los eventos válidos.
3. **Respaldo determinista en modelos chicos:** `qwen2.5:1.5b` invoca las 3 tools en los pedidos completos (Casos 1, 4, 5, 6 y 9) y redacta respuestas válidas en varios turnos (Caso 4, Caso 8 T1, Caso 9 T4, Caso 10 T2), pero en turnos cortos de seguimiento puede quedarse solo en `buscar_estilo`. La incorporación del mecanismo de respaldo en `evaluar_decision` y del validador de salida permitió evitar alucinaciones relacionadas con el stock o los precios en toda la batería.
4. **Brechas en los datos de inventario:** el análisis con `Fairlearn` mostró que aunque el modelo ML sea parejo, el servicio puede presentar igualmente resultados desiguales para talles `XL` y `XXL` si la base de stock está desbalanceada.

---

## 8. Limitaciones y trabajo futuro

- **Datos sintéticos y escala acotada:** el catálogo (16 productos / 58 variantes), las 8 guías y las 600 filas de entrenamiento son sintéticos para fines académicos. Para trasladar la solución a un entorno real, sería necesario conectarla con el catálogo de una tienda y entrenar el clasificador utilizando datos históricos de compras o de aceptación de recomendaciones.
- **Memoria en RAM:** `InMemorySaver` conserva las conversaciones mientras corre Streamlit, pero se borra al reiniciar el proceso. Como posible mejora, podría reemplazarse el mecanismo de persistencia actual por el checkpointer a `SqliteSaver` o a una base NoSQL (por ejemplo MongoDB) para persistir sesiones entre reinicios.
- **Embeddings pensados sobre todo para inglés:** `all-MiniLM-L6-v2` funcionó bien una vez calibrado el umbral en `0.50`, pero si el catálogo creciera con más eventos informales y sinónimos en español convendría pasar a un modelo multilingüe como `paraphrase-multilingual-MiniLM-L12-v2`.
- **Modelo local liviano (`1.5B`):** se eligió `qwen2.5:1.5b` para poder correr todo localmente en 8 GB de RAM. En equipos con mayor disponibilidad de memoria o GPU, la utilización de modelos de `7B` parámetros o superiores podría mejorar la naturalidad de las respuestas y reducir la dependencia del mecanismo de respaldo determinista en los turnos de seguimiento.

---

## 9. Conclusiones

El desarrollo permitió demostrar la viabilidad de integrar agentes con LLMs locales, RAG, bases de datos estructuradas y Machine Learning en una misma aplicación verificable:

- Pasar de un loop ReAct abierto a un grafo controlado en LangGraph resolvió los fallos principales de la primera iteración (recomendaciones sin evidencia, respuestas sin pedir datos faltantes y pérdida de contexto entre turnos), logrando **`17/17` tests** y **`14/14` casos** aprobados con verificación real de stock, talle, presupuesto y citas `[GUIA-XX]`.
- Incorporar el clasificador `LogisticRegression` sobre el filtro de SQLite mejoró el ranking frente a la búsqueda semántica pura (`NDCG@3` de `0.6846` a `0.9748` y 1.º candidato viable del `80%` al `100%`), y permitió explicar tanto a nivel global como local por qué se prioriza una prenda sobre otra.
- La incorporación de evaluación automática, un juez LLM complementado con auditoría manual y un análisis de *fairness* mediante `Fairlearn` permitió identificar limitaciones que no aparecen mirando solo el chat: la fragilidad de jueces LLM chicos en conversaciones largas y el impacto directo del desbalance de stock en talles grandes (`XL-XXL`).
