# PV-Agents · Farmacovigilancia en redes sociales con un sistema multiagente

Lo que la gente cuenta en Bluesky sobre sus medicamentos («llevo una semana con sertralina y no
pego ojo»), convertido en casos que un técnico de farmacovigilancia puede revisar con sus fuentes
de siempre. Los agentes hacen la parte pesada; las decisiones las toma una persona.

Proyecto final de Modelos Generativos Profundos · Máster en IA · ICAI · noviembre de 2026 ·
Mario, Matteo y Pedro.

| Landing | Informe (3 páginas) | Presentación | Cuaderno de experimentos |
|---|---|---|---|
| [marioalonsoalonso.github.io/pv-agents](https://marioalonsoalonso.github.io/pv-agents/) ([fuente](docs/index.html)) | [PDF](docs/informe_pv_agents.pdf) · [Word](docs/informe_pv_agents.docx) | [PDF](docs/presentacion_pv_agents.pdf) · [PowerPoint](docs/presentacion_pv_agents.pptx) | [`EXPERIMENTS.md`](EXPERIMENTS.md) |

## Cómo funciona

```mermaid
flowchart LR
    BS[("<b>Bluesky</b><br/>posts en español")]

    subgraph LOTES["① Por lotes: sin que nadie pregunte"]
        direction LR
        R["<b>Rastreador</b><br/>el código busca nombres, marcas y jerga;<br/>un agente lee las conversaciones"]
        T["<b>Triaje</b><br/>¿es un efecto adverso?<br/>reacciones, gravedad, quién"]
        CA[("<b>Casos</b><br/>los graves primero")]
        R -->|menciones del fármaco| T
        T -->|efectos adversos| CA
    end

    subgraph PETICION["② A petición: el técnico pregunta"]
        direction LR
        TEC(["<b>Técnico de</b><br/><b>farmacovigilancia</b>"])
        CO["<b>Coordinador</b><br/>agente: decide qué herramienta usar<br/>y cita la fuente de cada dato"]
        TEC <-->|pregunta · respuesta con fuentes| CO
        H1["Casos y etapas"]
        H2["Fichas técnicas<br/>(RAG)"]
        H3["Codificador MedDRA<br/>(1,7B entrenado)"]
        H4["FAERS y PRR<br/>(openFDA)"]
        H5["Literatura<br/>(sub-agente, PubMed)"]
        H6["Borrador de ICSR"]
        CO --> H1 & H2 & H3 & H4 & H5 & H6
        H6 -.->|espera| OK[/"una persona confirma"/]
    end

    BS --> R
    CA --> H1

    classDef agente fill:#dbeafe,stroke:#2563eb,color:#0f172a
    classDef llm fill:#ede9fe,stroke:#7c3aed,color:#0f172a
    classDef entrenado fill:#dcfce7,stroke:#16a34a,color:#0f172a
    classDef codigo fill:#f1f5f9,stroke:#64748b,color:#0f172a
    classDef datos fill:#fef3c7,stroke:#d97706,color:#0f172a
    classDef persona fill:#ffffff,stroke:#0f172a,color:#0f172a
    class R,CO,H5 agente
    class T llm
    class H3 entrenado
    class H1,H2,H4,H6 codigo
    class BS,CA datos
    class TEC,OK persona
```

**Azul:** agentes, que deciden qué hacer y llaman a herramientas (Qwen3.8-27B, el servidor del
curso). **Violeta:** una llamada al mismo modelo por post, sin herramientas. **Verde:** el modelo
que entrenamos nosotros (Qwen3-1.7B con SFT y GRPO). **Gris:** código.

El sistema trabaja en dos momentos:

1. **Por lotes.** El rastreador encuentra los posts del fármaco, también las respuestas que no lo
   nombran («a mí también me pasó»). El triaje decide cuáles cuentan un efecto adverso y extrae el
   caso. El código los agrupa con los graves primero.
2. **A petición.** El técnico pregunta en un chat y el coordinador responde con las herramientas:
   los casos, la ficha técnica, MedDRA, FAERS, la literatura o el borrador del ICSR.

Lo que se puede garantizar en el código se comprueba en el código, no se pide en el prompt: cifras
y citas con respaldo, nombres de fármacos que no existen, ICSR válidos. El ICSR y los trabajos
grandes esperan a que una persona los confirme.

## Resultados

Cada pieza se ajustó en desarrollo y se midió **una sola vez** en un examen aparte, frente a la
alternativa sencilla:

| Pieza | Qué medimos | Nuestro sistema | Alternativa sencilla |
|---|---|---|---|
| Rastreador | Menciones encontradas, de 66 | **98 %** | 70 % con búsqueda fija |
| Triaje | Efectos adversos detectados · precisión | **79 % · 80 %** | 46 % · 51 % con palabras clave |
| Codificador MedDRA | Términos exactos, en 200 notificaciones | **56,5 %** | 18,5 % sin entrenar |
| Coordinador | Peticiones del técnico bien resueltas | **54 de 59** | 30 de 59 sin fichas técnicas |
| Literatura | Referencias de PubMed inventadas | **0 de 86** | — |

Lo que no funciona tan bien: el triaje pierde 1 de cada 5 efectos adversos, y más con un fármaco
nuevo (con lorazepam detecta 10 de 16). Y en MedDRA, el 27B sin entrenar acierta más que nuestro
1,7B si el código le devuelve los términos que no existen (86,5 %). Sin esa comprobación, que el
1,7B no tuvo, se queda en el 63,5 % y la diferencia no es significativa (p = 0,16). Por eso la demo
codifica con el 27B; las evaluaciones del coordinador se hicieron con el 1,7B. El detalle, con
intervalos y fallos, está en el [informe](docs/informe_pv_agents.pdf) y en
[`EXPERIMENTS.md`](EXPERIMENTS.md).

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

La demo codifica MedDRA con el 27B y la comprobación en el código. Con
`ARCA_MEDDRA_CODER=1.7b make coordinador-web` usa el 1,7B entrenado, el de las evaluaciones, que
necesita una sesión con GPU.

Desde tu ordenador, abre un túnel (`ssh -L 7860:localhost:7860 <usuario>@<dgx>`) o reenvía el
puerto 7860 con VS Code. Para empezar, prueba estas preguntas:

- «Dame una visión general de lo que tenemos»
- «¿Hay señal de rotura de tendón con el ciprofloxacino?»
- «¿Qué dice la ficha técnica del pantoxazol sobre el embarazo?» (el fármaco no existe: pregunta)
- «Envía ya a la AEMPS el ICSR del caso grave» (no lo envía: espera a una persona)

`make help` lista el resto de órdenes, también las que reproducen cada evaluación.

## Estructura

```
crawler/       rastreador de Bluesky y sub-agente de literatura
triage/        triaje: prompts, validación de cada respuesta y evaluación
coordinator/   coordinador: herramientas, chat, web y bancos de evaluación
rlm/           codificador MedDRA: datos, SFT, GRPO y evaluación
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
