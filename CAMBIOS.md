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
