# Terrain — gerador de mundos em camadas (spec v2.0 + recursos e assentamentos)

Pipeline determinístico: **malha Voronoi → terra/mar → relevo → clima → hidrologia → biomas (solver de coerência) → recursos → regiões naturais → territórios → assentamentos → rotas** (parte determinística) **→ camadas narrativas** (campos novos nas entidades),
com interface web (Canvas 2D), persistência JSON versionada e exportação de contexto narrativo.

## Uso
```bash
pip install -r requirements.txt
python main.py check                       # valida os YAMLs (todos os problemas de uma vez)
python main.py generate --scenario japan_like --seed 7 --out saves/jp.json.gz
python main.py serve                       # http://127.0.0.1:8000
python -m pytest -q                        # ~165 testes (~140 s)
python tools/preview.py europe_like 3 biome   # PNG de depuração (precisa de Pillow)
```

## Estrutura (spec §6)
`core/` (config, random_engine, pipeline, derived, mesh/, layers/, solver/) · `models/` · `geometry/` · `persistence/` · `interface/` (api, inspector, static/) · `data/` (YAMLs) · `tests/` · `tools/`.

Cada estágio tem **stream de RNG próprio** (`sha256(seed:estágio)`), grava o hash da entrada e da saída, e pode ser regenerado a partir de
qualquer ponto (`Pipeline.run(from_stage, to_stage, seed_overrides, locks)`). Estágios dependentes ficam `stale` e nunca são reutilizados em silêncio.

## Arquivos de configuração (`data/`)
`biomes.yaml` e `transitions.yaml` (enviados, intactos), `biome_niches.yaml` (nichos, §9.3) e `generation_rules.yaml` (§9.4, **substitui o
antigo `generation_rules.yaml` do gerador v1**, que era de outro modelo). Chaves marcadas `(ext)` são extensões que a spec deixa em aberto.

## Decisões onde a spec era aberta (revise!)
| Tema | Decisão |
|---|---|
| Python | Testado em 3.12 (spec pede 3.13+); nenhum recurso exclusivo do 3.13 é usado. |
| Temperatura | `T = polo + (equador−polo)·cos(lat)` (curva configurável por expoente). |
| Precipitação | Curva por latitude × (piso + umidade·`maritime_gain`) × ganho por regime + orográfica. Curvas em `climate.*`. |
| `dry_months` | Curva monótona precip→meses secos, atenuada pelo frio (ar frio evapora pouco) + offset do regime. |
| Peso de contato entre biomas | Direção maior vence; peso relativo = `w / (100/nº biomas)`; vizinhos iguais × `cohesion`, diferentes pela média geométrica. |
| Rio (limiar) | Percentil **0.88** (spec: 0.92) — 0.92 dava redes curtas com 2.500–6.000 células. Basta voltar o valor no YAML. |
| Vulcões | Cada cordilheira pode abrigar 1 cone com `volcanic.probability`, limitado por `count`. |
| Lagos | Só o "núcleo" fundo (`lake_core_depth_ratio`) de uma depressão vira lago; a borda rasa vira terreno úmido. Depressões áridas fechadas viram sal (`endorheic`). |
| Campos extras | `endorheic` (bool) e `lake` (índice) em hidrologia; `biome=-1` em mar e lagos. |
| `flag_prior_boost` | Biomas de nicho por flag (vulcânico, endorreico) ganham multiplicador de prior; sem isso nunca apareceriam. |
| Locks | Territórios e biomas: células preservadas onde as restrições permitem; rios: reproduzíveis só com mesma seed. Resultado em `report.locks`. |
| Âncoras | `landmass_shape` (intent land/sea), `range_at`, `capital_at`; soft = viés, hard = força + verificação (`honored`/`unmet` + motivo). |
| Salvamento | `.json.gz` atômico (tmp + rename); floats quantizados com escala registrada (round-trip exato); arrays categóricos em RLE; campos/chaves desconhecidos são preservados. |
| Configuração salva | O arquivo guarda um *snapshot* dos YAMLs usados, então mundos antigos regeneram igual mesmo se os YAMLs mudarem. |

## Pontos de atenção
* A interface foi escrita e checada sintaticamente (`node --check`) e a API/arquivos estáticos são cobertos por testes, mas **não foi aberta
  num navegador real neste ambiente** — espere pequenos ajustes visuais.
* Calibração (altura de cordilheiras, chuva, nichos) é ponto de partida: gere vários seeds e ajuste os YAMLs.
* Tempo de um mundo completo (~11–13 mil células): 2–6 s.

## Nomenclatura genérica
O gerador não assume mundo medieval. **Território** é qualquer unidade política (reino, clã, turf de gangue...), com `properties.culture/history/notable_places`
vazios para camadas narrativas. **Região** é uma unidade *geográfica natural*, não administrativa, e não é filha de território. Os rótulos narrativos
(capital, centro de região) são **títulos** guardados em `settlement.properties.titles`, não categorias.

## Regiões naturais (`region`)
Agrupamento hierárquico de manchas (bacia hidrográfica x bioma) por dissimilaridade física: bacia, temperatura, precipitação, altitude, bioma dominante
e cristas (`generation_rules.yaml › region`). Cada região recebe um caráter derivado dos dados: `island, mountains, wetlands, desert, highlands, coast,
river_basin, hills, lowlands`, mais descritores, composição de biomas, rio principal etc. Território e região se cruzam livremente (uma bacia pode atravessar vários territórios).

## Recursos por célula (`resources`)
`res_ore`, `res_timber`, `res_game` (caça e pastoreio de animais selvagens), `res_fish`, `res_salt`, `res_fertile_land` (0..1). Parâmetros em `resources`.

## Assentamentos (`settlement`)
Categorias por **tamanho**: `metropolis`, `city`, `town`. **Porto é atributo** (`harbor`, `harbor_quality`), não categoria: metrópoles e cidades costeiras sempre têm porto
(`coastal_city_harbor`); vilas portuárias são geradas em enseadas abrigadas (`origin: harbor`). **Vilas de mineração** (`origin: mining`, `economy.primary: mining`) nascem em
terreno rico em minério mesmo com solo pobre. Cada território tem uma **capital** sorteada entre suas metrópoles (ponderada pela pontuação do sítio) e cada região natural
tem um **centro de região** (a capital é centro da região onde está). Marcadores: círculo = metrópole, quadrado = cidade, triângulo = vila; dourado = capital, prateado = centro de região, marrom = demais.

## Correções recentes
Lagos: só as depressões mais significativas viram lago (`lake_per_1000_land_cells`) e nenhum passa de `lake_max_cells`; rios que atravessam lagos são ligados
(`continues_as`, `through_lake`, `system_length_km`); fragmentos de rio < `min_river_edges` são descartados. Mares internos pequenos são sempre preenchidos.
Fronteiras: sementes não caem em ilhotas, suavização por maioria, poda de esporões e abertura morfológica removem tentáculos e istmos de 1-2 células.

## Rotas (`routes`)
Três tipos, entidades `route_NNN` (`world.routes`): **`trade_road`** (liga metrópoles e cidades), **`road`** (liga também vilas) e **`sea_route`** (liga assentamentos com porto e é o que une ilhas).
Caminhos de custo mínimo sobre a malha (relevo, declividade, dificuldade do bioma, terreno alagado, travessia de rios, lagos intransponíveis). A rede cresce de forma
gulosa: um elo só entra se a rede existente for `detour_ratio` vezes mais longa que uma estrada direta, então fica esparsa; estradas posteriores reaproveitam as
anteriores (`reuse_discount`) e se fundem. Cada rota guarda células, comprimento, custo efetivo, dias de viagem, **travessias** (vau se a ordem do rio <= `ford_max_order`, senão ponte),
**passes** de montanha, territórios atravessados, cruzamentos de fronteira, relevo e biomas. `Settlement`, território e célula expõem suas rotas no contexto narrativo.
Locks de rota mantêm o caminho enquanto os dois assentamentos existirem.

## Verificação da interface
`tools/ui_smoke.js` executa o `app.js` real contra respostas gravadas da API com um canvas simulado (sem navegador): liga todas as camadas, seleciona uma entidade de cada tipo
e conta quantos marcadores chegam ao canvas. `tests/test_ui_smoke.py` automatiza isso (precisa de `node`); ele reproduz o bug dos marcadores que sumiam. Ainda não substitui um teste visual em navegador.

## Ajustes desta rodada
* Marcadores: a chamada de desenho tinha sido removida numa refatoração; restaurada e coberta por teste.
* Terra e mar: mares internos reconquistados agora ficam **fora** do orçamento de área, então ilhas e penínsulas externas deixam de ser aparadas para compensá-los (`filled_inland_sea_cells` no relatório).
* Fronteiras: regularização em etapas (encaixe em rios/cristas, filtro de maioria 1 e 2 anéis, poda de esporões, abertura morfológica de raio 2 só nas interfaces entre territórios). Em `large_country`, arestas de interface caíram de ~850 para ~560 e células "finas" de 240 para ~35.

## Camadas narrativas
**Princípio:** o mundo determinístico, depois de **finalizado**, não muda mais; camadas narrativas só **adicionam campos** (`entity.narrative`) a entidades que já existem. Nada de entidade nova, nada de modelo de linguagem: tudo é heurístico, sorteado a partir de tabelas YAML genéricas e ponderado pelo que a geografia permite.

* **Finalizar** (`POST /api/finalize {"confirm": true}`, botão na interface, `main.py generate --finalize`): exige todos os estágios completos e atuais, grava o hash determinístico e torna o mundo imutável. Depois disso `Pipeline.run` lança `FrozenWorldError` (HTTP 409), `properties`/`metadata` não podem ser editados e **ao carregar o arquivo o hash é conferido** (adulteração da parte determinística é rejeitada; edição de `narrative` é sempre permitida).
* **`entity.narrative`** fica fora dos hashes determinísticos. Campos reservados: `name` (texto do usuário, nunca sobrescrito), `name_origin` (gerado), `_locked` (lista de campos que a regeneração preserva). Esquema de arquivo v2 (migração automática da v1).
* **Origem de nomes** (`names`, `POST /api/narrative/names`): para territórios, regiões naturais, assentamentos e rotas (inclusive marítimas) sorteia **por que** o lugar tem seu nome, entre as 280 origens de `data/narrative/name_origins.yaml` (inglês, canônico). A tradução vive em `data/i18n/pt-BR/name_origins.yaml` (mesmos ids; o mecanismo de merge fica para depois). O YAML é a **fonte de verdade e é editável à mão**; `tools/import_name_origins.py` foi só a importação inicial (recusa sobrescrever sem `--force`). Referência completa do formato e do vocabulário de `needs`/`boost`: **`docs/NARRATIVE_DATA.md`** (gerado por `tools/build_narrative_docs.py`; um teste garante que está atualizado e que todo requisito está descrito).
* **Dependências:** cada origem declara `needs` (requisitos checados no mundo) e `boost` (pesos). Uma origem "em referência a uma montanha próxima" só é elegível se há montanha na vizinhança, e a montanha concreta (região de montanhas ou pico) é gravada em `name_origin.reference`. Referências possíveis: rio, lago, bioma, região, território vizinho (com direção), assentamento (capital, com distância), rota (passe, vau, ponte), marco (pico, vale, caverna, cachoeira, nascente, ilha, península...), espécie de fauna do bioma, recurso, atividade econômica.
* **Ponderação:** pesos por categoria e tipo de entidade (`narrative_rules.yaml`), `boost` pelas camadas determinísticas (costa, altitude, clima, economia, fronteira, rotas...) e penalidades de diversidade (origem, categoria e referência já usadas). Magia/sobrenatural é uma *tag* desligada por padrão (`tags.magic`, caixa na interface).
* **Contexto:** `GET /api/context` (mundo), `GET /api/relations` (grafo de adjacências, hierarquia de assentamentos, rotas, sistemas fluviais) e o export de contexto de cada entidade já incluem `narrative`.
* Rotas marítimas continuam nos dados e no contexto, mas **não são desenhadas** no mapa nem no SVG.

## Ajustes recentes
* **Forma da terra:** corpos `compact` e `peninsular` agora são elipses que cabem dentro da margem de mar (antes um círculo dimensionado só pela área era mais alto que o mapa e a margem o cortava reto em cima e embaixo, sobretudo em `island_nation`). Parâmetro `landmass.margin_fit`.
* **Número de territórios:** `territories` no cenário (1 a 24, `limits.territories`); vazio = aleatório (`territory.count`). Na interface: campo "Territories". Vale ao gerar e ao regenerar a partir de `territory` (ou antes); só o hash do estágio `territory` muda, os anteriores permanecem. API: `territories` em `/api/generate` e `/api/regenerate`.
* **Botão "Generate name origins"** fica desabilitado até finalizar a geografia, com tooltip e texto explicando por quê.
