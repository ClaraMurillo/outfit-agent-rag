# Registro de cambios y problemas resueltos (Segunda iteración)

En este documento dejamos asentados los problemas que encontramos al revisar y correr la primera versión del repositorio, qué cambiamos en cada archivo y por qué tomamos esas decisiones.

## 1. Dependencias incompletas y entorno sin versiones fijas

**Qué pasaba:**
En `requirements.txt` figuraban los nombres sueltos de los paquetes sin versión, y además faltaba `langchain-huggingface` (que se importaba en `tools.py`). Al probar desde un entorno virtual limpio fallaba la importación, y hasta en el propio `README.md` había quedado un `pip install` extra aparte del `requirements.txt`. Tampoco había un archivo `.env.example` para configurar el modelo de Ollama sin tocar el código.

**Qué hicimos y por qué:**
Armamos un entorno limpio con Python 3.12, instalamos todas las dependencias necesarias y exportamos las versiones exactas en `requirements.txt`, como pide la consigna en la parte de entrega reproducible. Sumamos `.python-version` y `.env.example` para que cualquiera del grupo o de la cátedra pueda cambiar `OLLAMA_MODEL` (por ejemplo usar `qwen2.5:1.5b` o `qwen2.5:3b` en una notebook con 8 GB de RAM en vez de `qwen2.5:latest`) sin modificar `agent.py`.

## 2. Creación del índice de Chroma al importar `tools.py` y duplicación de chunks

**Qué pasaba:**
En la versión anterior, `tools.py` ejecutaba `retriever = inicializar_rag()` apenas se importaba el módulo. Eso traía dos errores: si alguien importaba `tools` antes de haber corrido `init_db.py`, el programa se caía porque todavía no existía `data/guias_estilo.txt`; y cada vez que se levantaba la app o el script de evaluación, `Chroma.from_documents` volvía a insertar los mismos fragmentos sobre `./data/chroma_db`, duplicando resultados.

**Qué hicimos y por qué:**
Pasamos toda la construcción de las colecciones de ChromaDB a `init_db.py`, borrando `data/chroma_db` antes de indexar para que correr `python init_db.py` sea idempotente. En `tools.py` dejamos funciones con carga diferida (`lru_cache`) que solo abren las colecciones ya creadas y avisan con un error claro si falta correr `init_db.py`.

## 3. IDs de productos metidos adentro de la guía de texto y catálogo muy chico

**Qué pasaba:**
`init_db.py` cargaba solo 6 filas en SQLite y un texto de 6 renglones donde los códigos (`S-001`, `V-001`, `C-001`) estaban escritos a mano dentro de los consejos de estilo. Por culpa de eso no había una búsqueda real de fichas de producto (como pide el punto 2 del Tema 2), no se podían citar fuentes identificables y para talle `L` solo existía `S-001` con stock 0, sin ninguna otra opción de saco en `L` para ofrecer como alternativa.

**Qué hicimos y por qué:**
Separamos el corpus en dos colecciones dentro de ChromaDB usando el mismo modelo `all-MiniLM-L6-v2` con distancia coseno:
- `guias_estilo`: 8 guías temáticas numeradas (`GUIA-01` a `GUIA-08`) sin códigos de inventario pegados adentro, para que el agente pueda respaldar sus consejos y citar la fuente real.
- `fichas_productos`: 16 productos (sacos, camisas, pantalones, vestidos, zapatos y corbata) con descripción de corte, material, temporada y ocasiones.

En paralelo ampliamos la tabla `inventario` de SQLite a 58 variantes por talle (`S` a `XXL`), conservando los casos originales (`S-001` disponible en `M` a $150 y agotado en `L`; `V-001` en `S` a $200) y sumando alternativas viables en `L` (como `S-003` a $175 y `S-005` a $130) para que el agente pueda resolver reemplazos reales cuando un producto no tiene stock.

## 4. Recomendaciones absurdas cuando no había evidencia en el RAG (Caso 3: ir a esquiar)

**Qué pasaba:**
En `resultados_evaluacion.json` de la primera entrega, cuando el usuario pedía ropa para ir a esquiar a la nieve, el retriever devolvía igual los 2 fragmentos menos lejanos (de casamientos y cócteles) y el modelo terminaba recomendando el saco `S-001` y la camisa `C-001` para esquiar.

**Qué hicimos y por qué:**
Medimos los puntajes reales de similitud coseno que devuelve `all-MiniLM-L6-v2` sobre nuestras consultas en español. Vimos que, al ser un modelo entrenado principalmente en inglés, dos oraciones cualesquiera en español ya tienen una similitud base alta: las consultas fuera de tema (esquí, fútbol, cocina) llegaban hasta `0.469`, mientras que las consultas válidas de eventos empezaban en `0.521`. Con ese dato calibramos `RAG_MIN_SIMILARITY=0.50` y además agregamos detección de actividades fuera de catálogo en el enrutamiento del grafo. Si no hay respaldo suficiente, el flujo corta antes de consultar SQLite e informa que no trabaja ese rubro.

## 5. Respuesta sin pedir datos obligatorios (Caso 2: dato faltante)

**Qué pasaba:**
Ante la entrada *"Tengo una fiesta el sábado, ¿qué me recomendás?"*, el loop ReAct anterior llamaba a `buscar_estilo` y listaba todas las prendas de todos los eventos posibles en lugar de frenar y preguntar de qué tipo de fiesta se trataba, qué talle usaba y qué presupuesto tenía.

**Qué hicimos y por qué:**
Reemplazamos el loop ReAct libre de dos nodos por un grafo de estados en LangGraph (`agent.py`). Cuando el usuario todavía no definió tipo de evento concreto, prenda buscada, talle o presupuesto, la arista condicional deriva al nodo `pedir_datos`, que pregunta únicamente lo que falta sin tocar el inventario ni sugerir códigos de catálogo. Tomamos esta decisión siguiendo lo visto en la Clase 6 sobre la escala de agencia: cuando las validaciones de negocio son fijas y se usa un LLM local chico, un flujo controlado en LangGraph es mucho más predecible que dejar que el modelo decida todo el camino solo.

## 6. Memoria conversacional entre turnos y alucinación de campos en modelos chicos

**Qué pasaba:**
El estado anterior solo guardaba la lista cruda de `messages` sin `checkpointer` ni un diccionario de preferencias acumuladas. Además, al probar diálogos de varios turnos con `qwen2.5:1.5b` (por ejemplo pedir *"mostrame otra alternativa distinta"* en un segundo turno), detectamos que `with_structured_output` a veces rellenaba por su cuenta un color (`bordo`) o una prenda propia (`"sí"`) que el usuario nunca había escrito, rompiendo el filtro del turno siguiente.

**Qué hicimos y por qué:**
Compilamos el grafo con `InMemorySaver` para mantener el estado por `thread_id`, guardando `preferencias`, `prendas_propias` y una lista de `excluidos` (para no repetir el mismo producto cuando piden otra opción). Para evitar que un modelo chico invente restricciones en mensajes cortos, combinamos la extracción con reglas deterministas sobre el texto del turno actual de modo que colores, talles, montos y prendas propias solo se actualicen si realmente aparecen mencionados.

## 7. Distinción de prendas propias, citas y diagnóstico de bloqueos

**Qué pasaba:**
En el Caso 1 original el usuario aclaraba *"ya tengo un pantalón negro"*, pero la respuesta final solo hablaba del saco `S-001` sin distinguir qué era propio y qué era compra, ni citar ninguna guía. Por otro lado, cuando fallaba el presupuesto en un color puntual (como pedir un vestido negro con $100), hacía falta identificar el bloqueo sobre esa prenda (`V-001` a $200) y verificar que el LLM no inventara precios ni talles inexistentes al redactar la explicación.

**Qué hicimos y por qué:**
En `agent.py` estructuramos el armado de la respuesta para separar siempre prendas propias del usuario y productos del catálogo (con código, talle, stock real y precio), incluyendo la cita `[GUIA-XX]` y un chequeo de salida que valida con expresiones regulares que todos los códigos, precios y guías nombrados pertenezcan a los datos verificados en ese turno. En el diagnóstico de restricciones priorizamos evaluar primero el color pedido por el usuario para distinguir con precisión cuándo el freno es stock agotado (Caso 4) y cuándo es presupuesto insuficiente (Caso 5).

## 8. Modelo de Machine Learning, explicabilidad y fairness por talle

**Qué pasaba:**
El objetivo general del trabajo práctico pide integrar agentes, tools, RAG y modelos de ML, y el Tema 2 propone como extensión ordenar candidatos con un puntaje de compatibilidad, compararlo con la búsqueda semántica y analizar explicabilidad o fairness. En la primera iteración no había ningún componente de ML.

**Qué hicimos y por qué:**
Creamos `modelo_ml.py` y `analisis_extension.py` apoyándonos en las notebooks de interpretabilidad y `fairlearn` de la cursada:
- Entrenamos un clasificador `LogisticRegression` estandarizado sobre 600 pares consulta-producto simulados (`Accuracy = 0.917`, `F1 = 0.902`, `ROC-AUC = 0.953` en test). Al principio vimos que un intercepto demasiado alto hacía que casi todo lo que coincidía en ocasión y presupuesto diera positivo sin importar el color o la estación; ajustamos la generación para que las seis variables (`coincide_ocasion`, `ajuste_presupuesto`, `coincide_temporada`, `formalidad_acorde`, `combina_color_propia` y `similitud_semantica`) aporten peso real y positivo.
- Comparamos el ordenamiento por similitud semántica sola contra el ranking combinado de stock + probabilidad ML en 15 escenarios: `NDCG@3` subió de `0.661` a `1.000` y la tasa de primer candidato viable pasó de `80%` a `100%`.
- Con `MetricFrame` de `fairlearn` medimos la cobertura de opciones viables entre talles estándar (`S-M-L`) y talles grandes (`XL-XXL`), encontrando una brecha de `0.75` (`100%` contra `25%` de consultas con stock viable, además de un precio mínimo promedio más caro en talles grandes).

## 9. Reemplazo del validador automático que daba falsos positivos

**Qué pasaba:**
En `evaluacion.py` se marcaba un caso como `APROBADO` si aparecía al menos una palabra de una lista (`len(coincidencias) > 0`). Por eso los casos 2 y 3 habían dado `APROBADO` aunque estaban mal resueltos, simplemente porque el texto contenía las palabras `"talle"` o `"disponible"`.

**Qué hicimos y por qué:**
Rehicimos `evaluacion.py` con 7 casos (los 5 originales más 2 conversaciones de múltiples turnos) y tres niveles de evaluación:
1. Métricas de recuperación del RAG (`Recall@3 = 1.00` y `MRR@3 = 0.9375`).
2. Validación estructural sobre el estado y el texto final (acción ejecutada, ausencia total de códigos de producto cuando faltan datos o evidencia, stock mayor a cero, suma dentro del presupuesto, mención de prenda propia y citas válidas), logrando `7/7` casos aprobados reales.
3. Un evaluador *LLM-as-a-judge* local corriendo sobre el mismo modelo de Ollama con salida JSON y rúbrica explícita, que comparamos manualmente caso por caso. En esa revisión manual vimos que el juez liviano (`qwen2.5:1.5b`) acertó en 6 de los 7 casos (`85.7%`), pero reprobó injustamente el Caso 2 porque interpretó que pedir talle y presupuesto era no responder, y en el Caso 5 copió literal el texto `"motivo breve"` del ejemplo de formato JSON. Dejamos ese hallazgo documentado porque muestra en la práctica por qué hay que calibrar y auditar a un juez LLM chico.

---

# Tercera iteración: conexión real de tools, limpieza de respuestas y separación asistente/juez

## 10. Invocación completa de `@tool` y reutilización de `ToolMessage` en `agent.py`

**Qué pasaba:**
Al revisar cómo funcionaba el grafo con `ToolNode`, vimos dos cosas: por un lado, el modelo liviano (`qwen2.5:1.5b`) llamaba a `buscar_estilo` y frenaba antes de invocar `buscar_fichas_productos` y `consultar_inventario`; por otro, `nodo_evaluar_decision` ignoraba los `ToolMessage` devueltos por `ToolNode` y repetía las consultas a ChromaDB y SQLite por su cuenta.

**Qué hicimos y por qué:**
- En `nodo_agente_tools` pasamos la lista `tools_pendientes` dentro del estado enviado al LLM y le indicamos que no escriba texto libre mientras queden herramientas sin ejecutar. Con eso `qwen2.5:1.5b` empezó a llamar a las tres tools (`buscar_estilo`, `buscar_fichas_productos` y `consultar_inventario`) en los pedidos completos (Casos 1, 4, 5, 6 y 9).
- En `nodo_evaluar_decision` guardamos las respuestas de cada `ToolMessage` en `salidas_tools` y parseamos los JSON devueltos por `buscar_fichas_productos` y `consultar_inventario`, dejando las llamadas directas solo como respaldo cuando el modelo saltea alguna tool.

## 11. Limpieza de citas, claves internas y talle obligatorio en `agent.py`

**Qué pasaba:**
Al leer las respuestas guardadas en `resultados_evaluacion.json` encontramos tres detalles molestos:
1. `_normalizar_citas_guia` generaba doble corchete (`[[GUIA-04]]`) cuando el LLM ya ponía corchetes.
2. Al pasar `"advertencia_prenda_propia": null` y `"candidato_descartado_por_stock": null` en el JSON de hechos, el modelo copiaba esos nombres internos en el mensaje al usuario.
3. En el Caso 7, la recomendación incluía `S-005` y `$130`, pero se olvidaba de escribir el talle (`L`).

**Qué hicimos y por qué:**
- Ajustamos el regex de `_normalizar_citas_guia` (`\[?\b(?:gu[ií]a|GUIA)[\s\-]*0?([1-8])\b\]?`) para no duplicar corchetes.
- Sacamos del diccionario de hechos las claves opcionales cuando son `None` y bloqueamos nombres internos (`advertencia_prenda`, `candidato_descartado`, `id_producto`) en `_validar_salida_rigurosa`.
- Agregamos `talle_ok` en `nodo_generar_respuesta` para exigir que el talle figure siempre en la respuesta.

## 12. Separación del modelo asistente y el modelo juez en `.env` y `evaluacion.py`

**Qué pasaba:**
En una notebook con 8 GB de RAM, `qwen2.5:1.5b` responde rápido como asistente, pero usarlo también como *LLM-as-a-judge* generaba muchos falsos negativos (`acuerdo = 0.25`, reprobando 6 de 8 casos correctos con motivos repetidos). Al probar `qwen2.5:3b` como juez, el acuerdo subió a `1.0`, confirmando que el problema estaba en el tamaño del modelo evaluador.

**Qué hicimos y por qué:**
Separamos las variables en `.env` y `.env.example`:
- `OLLAMA_MODEL=qwen2.5:1.5b` para el asistente (`agent.py` y `app.py`), manteniendo bajo consumo de RAM.
- `OLLAMA_JUDGE_MODEL=qwen2.5:3b` para el evaluador en `evaluacion.py` (si no se define, usa `OLLAMA_MODEL`), dejando registrados ambos modelos en `resultados_evaluacion.json`.

## 13. Ampliación del benchmark, extensión y ajuste del `README.md`

**Qué pasaba:**
El código ya tenía el Caso 8 multi-turno en `evaluacion.py` y 20 escenarios con `Kendall Tau` en `analisis_extension.py`, pero el `README.md` seguía mostrando el diagrama anterior sin `ToolNode`, 7 casos y 15 consultas de extensión.

**Qué hicimos y por qué:**
Actualizamos el diagrama, los casos y las métricas de la extensión (20 consultas: `NDCG@3` de `0.6846` en semántica pura vs. `0.9748` en ML + stock, `Kendall Tau = 0.3524`).

---

# Cuarta iteración: ajustes de validación, conversaciones largas e informe

## 14. Correcciones en `agent.py`, `tools.py` y `app.py`

**Qué pasaba:**
Al revisar a fondo el código y probar conversaciones más largas en Streamlit aparecieron varios puntos para arreglar:
1. Al reutilizar el JSON de `consultar_inventario` en `nodo_evaluar_decision`, se chequeaba `tipo` y `talle` pero no se recalculaban `viable` ni `estado` contra el `presupuesto` real de `preferencias`.
2. `buscar_fichas_productos` usaba `k=6`, dejando afuera uno de los 7 sacos del catálogo (que quedaba con puntaje `0.30` por defecto).
3. En algunas respuestas de `qwen2.5:1.5b` se filtraba tercera persona (*"El usuario tiene..."*) o la frase *"del JSON"*, y no se exigía explícitamente que apareciera el precio del producto principal y del complemento.
4. `_diagnosticar_restriccion` no cubría tres situaciones puntuales: cuando ya se mostraron todas las alternativas viables (`sin_mas_alternativas`), cuando los colores evitados dejan sin opciones (`color_descartado`), y cuando el usuario pide otra alternativa teniendo fijado un color que solo tiene un producto en el catálogo (`sin_mas_en_color`, como `S-004` en verde oscuro). Además, cuando no había una opción más barata, el mensaje de presupuesto repetía el mismo monto (`$220 o $220`).
5. El normalizador solo tomaba una prenda propia con color de una palabra, no cubría formas como *"en L"*, *"uso M"*, *"tengo 200"*, *"bajé a 150"* o respuestas cortas en el turno 2 después de pedir datos.
6. En `app.py`, el formateo de `precio_promedio_minimo` en la tabla de *fairness* fallaría si algún grupo daba `None`, y faltaban avisos claros si todavía no se había corrido `init_db.py` o si Ollama no respondía.

**Qué hicimos y por qué:**
- Recalculamos `viable` y `estado` contra `presupuesto` de `prefs` al reutilizar `ToolMessage` de `consultar_inventario` y ordenamos el complemento por puntaje ML.
- Subimos `k=10` en `buscar_fichas_productos` para cubrir todas las prendas de cada categoría.
- Pasamos los hechos al LLM en texto plano en español (en vez de JSON crudo), bloqueamos `"json"` y `"el usuario"` en `_validar_salida_rigurosa`, exigimos precio principal y de complemento, y registramos `origen_respuesta` (`llm` / `respaldo_determinista` / `regla_flujo`) y `llm_disponible` en el estado.
- Agregamos los diagnósticos `sin_mas_alternativas`, `color_descartado` y `sin_mas_en_color`, arreglamos el monto duplicado en bloqueos de presupuesto y sumamos `_extracto_explicacion_guia` para mostrar el cuerpo explicativo de cada guía y no solo su título.
- Ampliamos `_normalizar_texto_basico` (múltiples prendas propias con colores compuestos, conjugaciones `bajé`/`subir`, modo `esperando_datos` en turno 2) y agregamos validaciones amigables en `app.py` y rutas con `Path(__file__).resolve().parent` en `evaluacion.py` y `analisis_extension.py`.

## 15. Conversaciones largas (Casos 9 a 14), 16 tests y armado de `INFORME.md`

**Qué pasaba:**
Queríamos probar conversaciones de 4 y 5 turnos seguidos donde el usuario cambia preferencias, suma complementos, agota opciones o se va de tema y vuelve, y separar el informe técnico completo del `README.md` del repositorio.

**Qué hicimos y por qué:**
- Sumamos 6 escenarios largos en `evaluacion.py` (llevando el benchmark de 8 a **14 casos**) con registro de `traza_turnos` y chequeos turno por turno, protegimos la inicialización perezosa de ChromaDB/embeddings en `tools.py` con `threading.RLock` para evitar errores de concurrencia cuando `ToolNode` invoca varias tools RAG en paralelo en frío, y ampliamos `tests/test_sistema.py` a **17 tests** (`17 passed` con `pytest`).
- Corrimos `analisis_extension.py` y `evaluacion.py` completos con Ollama (`qwen2.5:1.5b` + juez `qwen2.5:3b`), logrando **14/14 casos aprobados** (100% estructural y 100% de acuerdo con el juez).
- Armamos `INFORME.md` con todo el desarrollo técnico, el detalle de los tests, los resultados y 5 capturas reales de Streamlit recorriendo el Caso 9 (`docs/capturas/`), y dejamos `README.md` acotado a instalación, uso rápido y comandos de validación.
