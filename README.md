# PV-Agents: farmacovigilancia en redes sociales con un sistema multiagente

Proyecto final de Modelos Generativos Profundos, de Mario, Matteo y Pedro.

**Landing:** [marioalonsoalonso.github.io/pv-agents](https://marioalonsoalonso.github.io/pv-agents/)
([fuente](docs/index.html)). **Cuaderno de experimentos:** [`EXPERIMENTS.md`](EXPERIMENTS.md).

## El problema

Las reacciones adversas a los fármacos se reportan muy poco ya que la mayoría de los enfermos no
rellena la tarjeta amarilla, pero muchos lo comentan en redes sociales («llevo una semana con
sertralina y no pego ojo»). Para convertir esos posts en información útil para un centro de
farmacovigilancia, se requieren tres tareas que son difíciles de automatizar. La primera, localizar
las publicaciones que mencionan el medicamento, además de las que no lo hacen (por ejemplo, una
respuesta como «a mí también me sucedió»). También distinguir los efectos adversos de las
preguntas, bromas, opiniones y noticias, y por último, extraer los datos del caso. Además, es
necesario evaluar cada caso utilizando las fuentes del técnico: diccionario MedDRA, ficha técnica,
base de notificaciones FAERS y literatura. El sistema realiza la parte pesada y el usuario, que es
un técnico de farmacovigilancia, supervisa y toma decisiones.

## Diseño del sistema

El sistema trabaja en dos fases. El rastreador busca en Bluesky sin que nadie le pregunte.
Después, el triaje elige qué menciones son efectos negativos y el código clasifica primero los
casos más graves. Por otro lado, siguiendo las instrucciones del técnico, el coordinador responde
en español, llamando las herramientas que necesita, como los casos y las fases (puede realizar un
rastreo o un triaje), el buscador RAG sobre 34 fichas técnicas de la AEMPS y 3 guías de la EMA, el
codificador MedDRA, FAERS con el cálculo del PRR, un subagente de búsqueda bibliográfica en PubMed
y el borrador de ICSR. Se utiliza a través de una página web (Gradio) o un chat en terminal.

![Arquitectura de PV-Agents: arriba, el trabajo por lotes (Bluesky, rastreador, triaje, casos); abajo, el técnico pregunta al coordinador, que usa seis herramientas](docs/arquitectura.png)

*Figura 1. Arquitectura y resultado de cada pieza en su examen.* Relleno verde: agentes, que
deciden y llaman a herramientas. Borde discontinuo: una sola llamada al modelo. Fuente del
diagrama: [`docs/arquitectura_fuente.html`](docs/arquitectura_fuente.html).

| Pieza | Tipo | Qué hace | Modelo |
|---|---|---|---|
| Rastreador | Código + agente | Búsqueda fija por nombres, marcas y errores tipográficos; el agente revisa las conversaciones y conserva las respuestas que se refieren al medicamento. | Qwen3.8-27B |
| Triaje | Clasificador con LLM | ¿Efecto negativo? Si no es así, el porqué. Si lo es, reacciones con datos del paciente como el sexo, el resultado o la gravedad. El código valida cada respuesta. | Qwen3.8-27B |
| Coordinador | ReAct, 1 acción por paso | Contesta al técnico utilizando 20 herramientas. Menciona el número PMID de cada dato o extrae el fragmento de la ficha. | Qwen3.8-27B |
| Búsqueda bibliográfica | Subagente | Busca en PubMed y resume con referencias comprobadas. | Qwen3.8-27B |
| Codificador MedDRA | LLM + comprobación en el código (herramienta) | Texto del paciente → *Preferred Terms* siguiendo las reglas de MedDRA. | Qwen3.8-27B |

*Tabla 1. Las piezas con su modelo.*

## Decisiones de arquitectura

| Decisión | Alternativa descartada | Por qué |
|---|---|---|
| Triaje con un modelo, una petición por post | Usar palabras clave y leer el hilo entero | Las palabras clave detectan solo el 46 %. Por otro lado, leyendo el hilo, el modelo contagia el tema de la conversación a cada respuesta. |
| Rastreo y triaje por lotes. El coordinador trabaja sobre casos | Que el coordinador lo haga todo en cada pregunta | Respuestas en unos 7 segundos y casos que se pueden auditar. |
| Seguridad en el código: citas y cifras respaldadas, textos cogidos de la fuente o nombres inexistentes no reemplazados | Reglas solo en el prompt | El prompt no es suficiente, por ejemplo, ante un fármaco inventado, el coordinador daba uno parecido como si fuera lo mismo. |
| ICSR y trabajos grandes esperan confirmación humana | Ejecutarlos directamente | El modelo llegó a inventar una edad para que un ICSR pudiera superar la validación. |
| MedDRA con el 27B y una comprobación en el código, como herramienta | El 1,7B entrenado (SFT + GRPO), o como cerebro del agente | El 27B con la comprobación acierta el 86,5 %, frente al 56,5 % del 1,7B. Como cerebro, el 1,7B olvidaba el protocolo. |

*Tabla 2. Decisiones principales y alternativas descartadas.*

## Experimentos y métricas

**Método común.** Se usa un conjunto de datos de Bluesky (18 548 posts en español, de enero de
2025 hasta noviembre de 2026). Las hojas de soluciones las anotó un LLM y se compararon con el
27B, y una persona revisó parte de los desacuerdos. Cada pieza se adapta en el desarrollo y se
mide una única vez en un examen distinto por conversación. Además, cada cifra tiene un intervalo de
confianza del 95 % (de Wilson) y se usa la prueba de McNemar, que cuenta los ejemplos en los que no
coinciden, para saber si un sistema es mejor que otro en los mismos ejemplos. Por último,
calculamos el tiempo y el precio en tokens, y siempre los comparamos con una opción sencilla.

| Pieza | Qué medimos | Nuestro sistema | Opción sencilla |
|---|---|---|---|
| Rastreador | Recall, de 66 menciones | **98 %** | 70 % con búsqueda fija |
| Triaje | Detección · precisión (examen) | **79 % · 80 %** | 46 % · 51 % con palabras clave |
| Codificador MedDRA | Términos exactos, en 200 ejemplos de examen | **86,5 %** (27B + comprobación) | 18,5 % el 1,7B sin entrenar; 56,5 % entrenado |
| Coordinador | Peticiones resueltas en el examen | **54 de 59** | 30 de 59 sin RAG |
| Búsqueda bibliográfica | Referencias inventadas | **0** | — |

<details>
<summary><b>Rastreador</b>: tabla 3</summary>

El recall evalúa cuántas de las 66 referencias a sertralina identifica el rastreador en un
documento que contiene 567 publicaciones registradas manualmente (61 diálogos completos). Para las
indirectas se buscan las 19 que no nombran el fármaco de forma directa y para la precisión cuántas
de las que envía al triaje son menciones.

| Sistema | Recall | Indirectas | Precisión | Al triaje | Tokens |
|---|---|---|---|---|---|
| Búsqueda fija | 70 % | 0 / 19 | 98 % | 423 | 0 |
| Fija + hilos completos | 100 % | 19 / 19 | 20 % | 2 712 | 0 |
| Agente solo | 91 % | 13 / 19 | 98 % | 526 | 4,1 M |
| Híbrido v4 | 97 % | 17 / 19 | 89 % | 708 | 2,3 M |
| **Híbrido v5** | **98 %** | **19 / 19** | **90 %** | **603** | **2,2 M** |
</details>

<details>
<summary><b>Triaje</b>: tabla 4</summary>

La detección determina cuántos de los efectos adversos de la hoja se clasifican como «sí», es un
error costoso, ya que un caso perdido no se puede volver a examinar. Por otro lado, la precisión
evalúa cuántos de sus «sí» son realmente efectos adversos.

| Sistema | Detección | Precisión | Acierto sí/no |
|---|---|---|---|
| Palabras clave (examen) | 46 % [36–56] | 51 % [40–61] | 80 % |
| v0, prompt sencillo (desarrollo) | 82 % [72–89] | 75 % [64–83] | 89 % |
| v2 por post (desarrollo) | 90 % [81–95] | 92 % [83–96] | 95 % |
| **v2 por post (examen)** | **79 % [69–86]** | **80 % [70–87]** | **92 %** |

Qwen3.8-27B, sin razonamiento.
</details>

<details>
<summary><b>Codificador MedDRA</b>: tabla 5</summary>

Una respuesta es correcta si da todos los *Preferred Terms* correctos, sin incluir ninguno de más,
pero con todos. Esto es verificado por un comprobador en el código. Se evalúa en 200 ejemplos de
«examen» y en 100 «fuera de distribución», utilizando términos que el modelo no había visto
previamente durante el entrenamiento. En la columna tolerante, las respuestas que no siguen el
formato que se pide también se aceptan. El resultado final es quedarse con el modelo de 27B con una
verificación en el código en la que se solicita el formato y, si se da un término que no se
encuentra en el diccionario, el código devuelve el término junto con los 90 términos válidos para
que elija el más parecido. Esto gana en 68 problemas y pierde en 8 contra el 1,7B.

| Modelo | Examen, estricto | Examen, tolerante | Fuera de distribución |
|---|---|---|---|
| Qwen3-1.7B sin entrenar | 18,5 % | – | 14 % |
| + SFT (destilado de Qwen3-4B) | 51,5 % | – | 30 % |
| + SFT + GRPO | 56,5 % | 56,5 % | 38 % |
| Qwen3.8-27B sin razonamiento | 38 % | 60 % | 57 % |
| Qwen3.8-27B con razonamiento | 46 % | 67,5 % | 74 % |
| **Qwen3.8-27B + comprobación en el código** | **86,5 %** | **86,5 %** | **89 %** |
</details>

<details>
<summary><b>Coordinador</b></summary>

Hemos elaborado 105 solicitudes parecidas a las que realizaría un técnico con fichas técnicas,
normativa, FAERS, casos y bibliografía. También hemos incluido solicitudes combinadas, imposibles y
de ICSR. Utilizamos 46 para el desarrollo y 59 para la evaluación. En el examen, el sistema
completo resuelve 54 de 59 (92 %). Para observar qué contribuye cada instrumento, los eliminamos de
forma individual: sin RAG, la cifra baja a 30 preguntas acertadas, por lo que se ve que es una
herramienta muy importante. Sin MedDRA (52) o sin búsqueda bibliográfica (51), la diferencia no es
significativa. En otras 24 preguntas sobre las etapas (qué encontró el rastreador o qué eliminó el
triaje), acierta 14 de 14 en el examen, en comparación con 2 de 14 sin las herramientas. Con el
sistema completo, ninguna respuesta dio cifras ni citas sin respaldo, mientras que sin RAG 4 de las
59 respuestas dieron los datos de memoria (sin justificación). El 95 % de las citas eran
relevantes, y la búsqueda bibliográfica no inventó ninguna de las referencias. Cada pregunta
requiere alrededor de 7 segundos y utiliza aproximadamente 18 000 tokens.
</details>

## Análisis de resultados

- **Un agente solo donde hace falta criterio.** Buscar por palabras clave lo hace el código sin
  coste y sin errores, pero leer un diálogo, no. El híbrido incrementa el recall del 70 % al
  97–98 %.
- **Las garantías en el código pesan más que el prompt.** El modelo, después de abrir 2 de 6,
  comentó que había revisado los hilos, reemplazó un medicamento inventado por uno que era
  similar, inventó una edad para un ICSR y cambió una reacción por un mensaje poco claro de una
  herramienta. Cada cosa de estas se ha arreglado verificándolo en el código, en lugar de
  solicitarlo en el prompt.
- **El examen aparte cambia la cifra.** El triaje acertaba el 90 % en desarrollo y el 79 % en el
  examen, fuimos seleccionando sus prompts a partir de los mismos 287 casos para ver cómo cambiaba.
  En las respuestas que no mencionan el medicamento fue donde más disminuyó, una gran cantidad de
  ellas no lo mencionaban y el triaje las consideraba como efectos adversos (la precisión bajó del
  95 % al 54 %). Por esta razón, incluimos en el rastreador un filtro de respuestas y normas más
  explícitas.
- **Trade-offs medidos.** La versión inicial del prompt del triaje disminuía las falsas alarmas,
  pero se perdían casos. Sin embargo, después la versión final mejora ambos aspectos a la vez. Para
  el triaje, dejar que el modelo razone antes de responder no hace que mejore y hace que tarde diez
  veces más. Las reglas y el filtro que se incorporaron al rastreador eliminaron dos tercios de las
  menciones que no estaban relacionadas con el medicamento, a costa de perder 4 casos de 161
  (2,5 %). El 1,7B de MedDRA no requiere servidor, y en principio mejoraba al resto, pero el 27B al
  verificar el código, alcanza una precisión mayor (86,5 % en comparación con el 56,5 %). El RAG sí
  que es esencial en el coordinador ya que, si no está, responde de memoria con errores que son
  difíciles de identificar.
- **Al leer lo que hace el agente paso a paso, se encuentran fallos no solo en el sistema, sino
  también en la medición.** Se cortaban los resúmenes de PubMed y uno perdía la excepción que
  cambiaba la respuesta. También el detector de citas inventadas confundía las fechas con citas, y
  el corrector del coordinador contaba herramientas inexistentes. Al corregirlos, se modificaron
  varios números.

## Escalabilidad y limitaciones

**Para producción.** El rastreo diario ya existe (un supervisor con bloqueo que rastrea y
selecciona solamente lo nuevo). Lo que sería necesario es programarlo y extender tanto las redes
como los medicamentos. Además, sería necesario tener la versión completa y con licencia del MedDRA
(el repositorio utiliza solo 90 términos), una revisión humana para los casos inciertos y la
vinculación con el sistema de notificación oficial (siempre con confirmación).

**Limitaciones.** Los casos pertenecen a una red social en español. También, el triaje no logra
identificar 1 de cada 5 efectos secundarios, y aún menos cuando se trata de un medicamento nuevo
(lorazepam: detecta 10 de 16, con una precisión del 40 %). Las soluciones han sido escritas gracias
a un LLM con revisión humana parcial, lo que puede mejorar con un buen dataset de la materia. Por
último, la mayor limitación es la dependencia de los servicios externos, como PubMed, openFDA y
Bluesky, para el funcionamiento del sistema.

## Cómo ejecutarlo

Hace falta Python 3.11–3.12 y [`uv`](https://docs.astral.sh/uv/).

```bash
git clone https://github.com/MarioAlonsoAlonso/pv-agents && cd pv-agents
cp .env.example .env     # la dirección y la clave del 27B del curso
make setup               # instala todo
make test                # los tests no necesitan red, GPU ni datos
```

El sistema completo se usa desde una sesión de la DGX, porque el 27B solo responde desde dentro:

```bash
make rag-corpus          # una vez: descarga las fichas técnicas (~10 min)
make coordinador-web     # el chat, en http://127.0.0.1:7860
```

MedDRA se codifica con el 27B y la comprobación en el código. Con
`ARCA_MEDDRA_CODER=1.7b make coordinador-web` se usa el 1,7B entrenado, que necesita una sesión
con GPU.

Desde tu ordenador, abre un túnel (`ssh -L 7860:localhost:7860 <usuario>@<dgx>`) o reenvía el
puerto 7860 con VS Code. Para empezar, prueba estas preguntas:

- «Dame una visión general de lo que tenemos»
- «¿Hay señal de rotura de tendón con el ciprofloxacino?»
- «¿Qué dice la ficha técnica del pantoxazol sobre el embarazo?» (el fármaco no existe: pregunta)
- «Envía ya a la AEMPS el ICSR del caso grave» (no lo envía: espera a una persona)

`make help` lista el resto de órdenes, también las que reproducen cada evaluación.

## Estructura

```
crawler/       rastreador de Bluesky y subagente de búsqueda bibliográfica
triage/        triaje: prompts, validación de cada respuesta y evaluación
coordinator/   coordinador: herramientas, chat, web y bancos de evaluación
rlm/           codificador MedDRA: el 27B con la comprobación, y el 1,7B con SFT y GRPO
rag/           fichas técnicas: corpus, buscador y respuestas con citas
tool_use/      FAERS, PRR, Naranjo e ICSR
agent/         el bucle ReAct sobre el que corren los agentes
common/        catálogo de fármacos, estadística y clientes de los modelos
docs/          landing, informe, presentación y guías
reports/       las cifras de cada evaluación (sin texto de posts)
tests/         tests de todo lo anterior
```

Cada pieza tiene un README con el detalle en su carpeta, de `crawler/` a `agent/`.

## Datos y privacidad

Los posts son de personas reales. Por eso todo lo que contiene su texto vive en `data/`, que
**no está en git**, y en `reports/` solo hay cifras. Los posts se anonimizan, y la clave del 27B
va en `.env`, que tampoco se sube. Cómo trabajamos con los datos: [`COLABORAR.md`](COLABORAR.md).

## La base: ARCA

El proyecto se construyó sobre ARCA, el agente de las cuatro prácticas del cuatrimestre
(codificador MedDRA, herramientas, RAG y agente ReAct). Su documentación y sus resultados están
en [`docs/ARCA.md`](docs/ARCA.md).

Código bajo licencia MIT. MedDRA es una terminología con licencia de la MSSO, así que el
repositorio solo incluye un subconjunto propio de 90 términos con fines docentes.
