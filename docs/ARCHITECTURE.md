# duelab — архітектура

Схеми відповідають коду на коміті `d3472cf`. Кожна відповідає на одне
питання; рішення і їхні причини — у `DESIGN.md`.

1. [Модулі й залежності](#1-модулі-й-залежності) — що з чого імпортується.
2. [Один кадр: `step`](#2-один-кадр-step) — у якому порядку застосовуються правила.
3. [Стани бійця](#3-стани-бійця) — з якого стану в який і через що.
4. [Модель даних](#4-модель-даних) — що лежить у стані, конфігу й подіях.
5. [Кадр у переглядачі](#5-кадр-у-переглядачі) — як людина взаємодіє з ядром.
6. [Цільова архітектура](#6-цільова-архітектура-m1m5) — куди все це рухається.

## 1. Модулі й залежності

Ядро (`core`) нічого не знає ні про переглядач, ні про ботів. Стрілка = «імпортує».
Тести-охоронці (`tests/test_core_purity.py`) не дають ядру імпортувати
`random`, `time`, `pygame`, `numpy` тощо.

```mermaid
flowchart TB
    subgraph core["duelab.core — чисте детерміноване ядро"]
        intmath["intmath<br/>div, mod, clamp"]
        pcg["pcg<br/>PCG32: seed, below, chance"]
        moves["moves<br/>MoveSpec, AttackSpec, ParrySpec,<br/>ShieldStrikeSpec, RollSpec, ShieldSpec,<br/>DEFAULT_MOVESET, LOADOUTS"]
        events["events<br/>Hit, Blocked, Parried, Feinted"]
        activity["activity<br/>Activity, activity_of,<br/>frames_left"]
        state["state<br/>Config, Fighter, State, Outcome"]
        step["step<br/>step(), Action, do_move()"]
    end
    subgraph bot["duelab.bot — боти як дані (M1)"]
        spec["spec<br/>BotSpec, PolicyParams,<br/>JSON: parse / load / dump"]
        runtime["runtime<br/>bot_start, bot_act:<br/>затримка реакції, RNG зі стану"]
        policy["policy<br/>parametric_policy:<br/>правила 0–5 (з 1a, 1b)"]
        match["match<br/>match_config, play:<br/>бот проти бота"]
    end
    subgraph envs["duelab.envs — навчання (M2)"]
        vs_bot["vs_bot<br/>VsBotEnv: агент проти бота,<br/>затримка агента, маски дій"]
        observation["observation<br/>єдиний енкодер: 68 ознак,<br/>відносно агента"]
        rewards["rewards<br/>пресети винагороди"]
    end
    subgraph agents["duelab.agents — навчання й оцінка (M2)"]
        train["train<br/>MaskablePPO / PPO, runs/&lt;name&gt;/"]
        evaluate["evaluate<br/>частка перемог на фіксованих seed"]
        series["series<br/>бот × seed процесами train,<br/>summary.md з CI"]
    end
    subgraph analysis["duelab.analysis — аналіз, читає ядро"]
        matchups["matchups<br/>«хто кого б'є» → docs/matchups.html"]
        states["states<br/>граф станів з випадкових боїв → docs/states.html"]
        stamina["stamina<br/>економіка витривалості → docs/stamina.html"]
        traces["traces<br/>чим виграє навчений агент:<br/>події на раунд"]
    end
    subgraph viewer["duelab.viewer — pygame, лише читає ядро"]
        controls["controls<br/>кнопки → дії, буфер вводу"]
        gamepad["gamepad<br/>геймпади (SDL game controller)<br/>→ ті самі кнопки"]
        players["players<br/>IdleDummy, RandomDummy,<br/>BotPlayer, make_players"]
        agent_player["agent_player<br/>AgentPlayer: навчений агент<br/>(лише з extra ml)"]
        animation["animation<br/>поза спрайта за станом"]
        spritesheet["spritesheet<br/>завантаження, малювання"]
        app["app<br/>Viewer, main()"]
    end

    pcg --> intmath
    state --> pcg
    state --> intmath
    state --> moves
    step --> state
    step --> moves
    step --> events
    step --> intmath

    spec --> moves
    runtime --> spec
    runtime --> step
    runtime --> state
    runtime --> pcg
    policy --> runtime
    policy --> step
    match --> policy
    match --> runtime
    match --> step

    activity --> step
    observation --> activity
    train --> vs_bot
    train --> evaluate
    series -.->|"процеси"| train
    evaluate --> vs_bot
    vs_bot --> observation
    vs_bot --> runtime
    vs_bot --> policy
    vs_bot --> step
    vs_bot --> rewards
    rewards --> state

    matchups --> step
    matchups --> activity
    states --> step
    states --> activity
    stamina --> step
    stamina --> activity
    traces --> vs_bot
    traces --> evaluate
    controls --> step
    controls --> state
    players --> step
    players --> pcg
    players --> policy
    players --> runtime
    players -.->|"runs/&lt;name&gt;"| agent_player
    agent_player --> train
    agent_player --> observation
    agent_player --> vs_bot
    agent_player --> runtime
    animation --> step
    animation --> events
    spritesheet --> animation
    app --> controls
    app --> gamepad
    gamepad --> controls
    app --> players
    app --> animation
    app --> spritesheet
    app --> step
```

## 2. Один кадр: `step`

`step(state, actions, cfg) -> (state, events)` — єдина функція переходу.
Обидва бійці обробляються однаково, а влучання обох перевіряються на тих
самих позиціях і застосовуються разом — тому одночасні удари дають обмін, і
номер гравця не дає переваги.

```mermaid
flowchart TB
    start(["step(state, actions)"]) --> over{"раунд уже скінчено?"}
    over -- "так" --> err(["ValueError"])
    over -- "ні" --> adv

    subgraph adv["Крок 1 — кожен боєць окремо: _advance"]
        direction TB
        a1{"оглушений?<br/>stun > 0"} -- "так" --> a1y["stun − 1<br/>тип оглушення зберігається"]
        a1 -- "ні" --> a2{"зайнятий прийомом?"}
        a2 -- "так" --> a3{"FEINT і вікно фінту?"}
        a3 -- "так" --> a3y["прийом скасовано, подія Feinted<br/>+ відновлення витривалості;<br/>прийом у борг → виснаження"]
        a3 -- "ні" --> a3n["наступний кадр прийому"]
        a2 -- "ні" --> ax{"прийом щойно скінчився<br/>і був у борг?"}
        ax -- "так" --> axy["виснаження:<br/>борг × exhaustion_per_debt кадрів"]
        ax -- "ні" --> a4{"обрано прийом<br/>і витривалість > 0?"}
        a4 -- "так" --> a4y["почати прийом, сплатити вартість (не нижче 0),<br/>нестача — борг;<br/>суперник у parry-stun → варіант-ріпост"]
        a4 -- "ні" --> a5{"BLOCK?"}
        a5 -- "так" --> a5y["блок"]
        a5 -- "ні" --> a5n["ходьба або IDLE<br/>+ відновлення витривалості"]
    end

    adv --> walls["Крок 2 — стіни і min_gap<br/>перекат, що вперся в суперника, проскакує,<br/>якщо решта перекату приземлить його за min_gap позаду;<br/>наїзд гасять лише кроки вперед, порівну;<br/>перетнутий у прийомі чи оглушенні — спиною (turned)"]
    walls --> hits

    subgraph hits["Крок 3 — влучання, для кожного атакувальника"]
        direction TB
        h1{"атака ACTIVE,<br/>ще не влучала,<br/>не спиною, gap ≤ range?"} -- "ні" --> h0["нічого"]
        h1 -- "так" --> hd{"суперник у невразливих<br/>тіках перекату?"}
        hd -- "так" --> hdy["Dodged: удар проходить крізь,<br/>атака ще жива"]
        hd -- "ні" --> hb{"суперник спиною?"}
        hb -- "так" --> h4
        hb -- "ні" --> hs{"суперник за щитом<br/>shield strike<br/>(підготовка / активна)?"}
        hs -- "так" --> hsy["Absorbed: HP не втрачено, стаміна —<br/>як за блок важким щитом (нестача — борг);<br/>атакувальник — мікрооглушення guard_stun"]
        hs -- "ні" --> h2{"суперник у вікні<br/>парирування<br/>(і це не shield strike)?"}
        h2 -- "так" --> h2y["Parried: атакувальник перерваний<br/>і в parry-stun; парирувальник вільний"]
        h2 -- "ні" --> h3{"суперник блокує?"}
        h3 -- "так" --> h3y["Blocked, blockstun; легкий щит: chip + guard_damage;<br/>важкий: без chip, absorb% шкоди в стаміні;<br/>shield strike: його guard_damage; нестача — борг"]
        h3 -- "ні" --> h4["Hit: шкода, hitstun, відкид,<br/>прийом суперника перервано"]
        h4 -.- h4n["у parry-stun, виснажений чи спиною (backstab) → crit_damage;<br/>атака в борг → бонус відчаю;<br/>по броні heavy легкою атакою → лише шкода, heavy триває"]
    end

    hits --> fin["Крок 4 — результат раунду<br/>нокаут, подвійний нокаут, ліміт кадрів"]
    fin --> done(["новий State + події кадру"])
```

## 3. Стани бійця

Стан бійця не зберігається як одне поле: він випливає з `move`,
`move_frame`, `stun`, `blocking`, `parry_stunned`, `exhausted`. Діаграма показує, які
комбінації можливі і що їх змінює. Влучання (`Hit`) переводить у hitstun
**з будь-якого** стану, крім вікна парирування; щоб не захаращувати схему,
показано лише основні такі переходи. Повний граф, знятий з ядра, з
причинами й числами на кожній стрілці — [`states.html`](states.html).

```mermaid
stateDiagram-v2
    direction LR
    [*] --> Free

    Free --> Startup: прийом, витривалість > 0
    Free --> Blocking: BLOCK
    Blocking --> Free: інша дія
    Free --> Roll: перекат, витривалість > 0
    Blocking --> Roll: перекат
    Roll --> Roll: Dodged (невразливі тіки), проскочив за спину
    Roll --> Free: total кадрів
    Roll --> Hitstun: Hit після невразливих тіків
    Roll --> Exhausted: перекат був у борг
    Free --> Free: ходьба, IDLE, відновлення

    Startup --> Active: startup кадрів
    Active --> Recovery: active кадрів
    Startup --> Free: FEINT у вікні фінту
    Recovery --> Free: recovery кадрів
    Recovery --> Exhausted: прийом був у борг
    Startup --> Exhausted: FEINT прийому в борг
    Blockstun --> Exhausted: блок у борг
    Hitstun --> Exhausted: борг лишився з перерваного прийому
    Exhausted --> Free: борг × exhaustion_per_debt кадрів
    Exhausted --> Hitstun: Hit = крит, замінює виснаження

    Blocking --> Blockstun: Blocked
    Blockstun --> Free: blockstun минув

    Free --> Hitstun: Hit
    Startup --> Hitstun: Hit
    Recovery --> Hitstun: Hit
    Hitstun --> Free: hitstun минув

    Active --> ParryStun: атаку парирували
    ParryStun --> Hitstun: Hit = крит
    ParryStun --> Free: parry_stun минув

    Hitstun --> KO: HP = 0 від влучання
    Blockstun --> KO: HP = 0 від chip
    KO --> [*]
```

Що позначає кожен стан у полях `Fighter` (у коді цю класифікацію дає
`core.activity.activity_of` → `Activity`; її читають енкодер і переглядач):

| Стан | Поля |
| --- | --- |
| Free | `move = None`, `stun = 0`, `blocking = False` |
| Startup / Active / Recovery | `move ≠ None`, фаза = `spec.phase(move_frame)`; `riposte = True` — граємо варіант-ріпост |
| Blocking | `blocking = True`, `stun = 0` |
| Blockstun | `blocking = True`, `stun > 0` |
| Hitstun | `stun > 0`, без прапорців |
| ParryStun | `parry_stunned = True`, `stun > 0` |
| Exhausted | `exhausted = True`, `stun > 0`; борг прийому (`debt`) живе в полі, доки прийом триває |
| Roll | `move` — `RollSpec`; невразливий на фазі STARTUP; `roll_dir` — напрямок на екрані, 0 після того, як проскочив |
| KO | `hp = 0`, у `State.outcome` — результат раунду |

## 4. Модель даних

Усе — незмінні (`frozen`) dataclass-и з цілими числами. Прийоми — це
**дані**, а не код: набір прийомів кожного гравця лежить у `Config`, тож
боти з власними прийомами (M1) не потребують змін ядра.

```mermaid
classDiagram
    direction LR

    class Config {
        arena_width, min_gap, start_gap
        walk_forward, walk_back
        max_hp, max_stamina, regen
        exhaustion_per_debt, desperation
        time_limit
        movesets: Moveset × 2
        shields: ShieldSpec × 2
    }
    class State {
        frame
        fighters: Fighter × 2
        rng: Rng
        outcome: Outcome або None
    }
    class Fighter {
        x, hp, stamina
        debt
        move, move_frame, riposte, move_hit, stake
        stun, blocking, parry_stunned, exhausted
        roll_dir, turned
    }
    class Rng {
        state, inc
    }
    class Outcome {
        <<enum>>
        P0_WINS
        P1_WINS
        DRAW
    }
    class MoveSpec {
        name
        startup, active, recovery
        stamina_cost
        phase(frame) Phase
    }
    class AttackSpec {
        range, damage, crit_damage
        hitstun, blockstun
        chip, guard_damage
        feint_until, knockback, armor
        riposte: AttackSpec або None
    }
    class ParrySpec {
        parry_stun
    }
    class ShieldStrikeSpec {
        guard_stun
    }
    class RollSpec {
        direction, distance
        travelled(frame)
    }
    class ShieldSpec {
        name, absorb
    }
    class Event {
        <<union>>
        Hit: attacker, move, damage, crit, riposte, desperate, armored, backstab
        Blocked: attacker, move, chip, riposte, debt
        Absorbed: attacker, move, debt, riposte
        Parried: attacker, move, riposte
        Feinted: attacker, move, riposte
        Dodged: attacker, move, riposte
    }

    State *-- Fighter
    State *-- Rng
    State --> Outcome
    Config o-- MoveSpec : movesets
    MoveSpec <|-- AttackSpec
    MoveSpec <|-- ParrySpec
    AttackSpec <|-- ShieldStrikeSpec
    MoveSpec <|-- RollSpec
    Config o-- ShieldSpec : shields
    AttackSpec --> AttackSpec : riposte
    Fighter ..> MoveSpec : move = індекс у наборі
```

Дія гравця — ціле число: `0..4` — `Action` (`IDLE`, `FORWARD`, `BACK`,
`BLOCK`, `FEINT`), `5 + k` — почати прийом `k` (`do_move(k)`). Розмір
дискретного простору дій = `5 + len(moveset)`.

## 5. Кадр у переглядачі

Переглядач тримає власний стан лише для відображення (буфер вводу, коли
почалось оглушення, як давно скінчився раунд); ядро про нього не знає.

```mermaid
sequenceDiagram
    autonumber
    participant K as Клавіатура
    participant C as Controller (controls)
    participant O as Гравець-не-людина (players: манекен або бот)
    participant S as core.step
    participant A as Animator (animation)
    participant D as Малювання (app + spritesheet)

    K->>C: натиснуті й утримувані кнопки
    C->>C: буфер прийому, якщо боєць зайнятий
    C-->>S: дія гравця-людини
    O-->>S: дія іншого гравця (бот ще й просуває RNG матчу)
    S-->>A: новий State + події
    A->>A: запам'ятати початок оглушень, ходьбу
    A-->>D: поза спрайта для кожного бійця
    D->>D: камера, тіла, дальність, смуги, журнал
```

## 6. Цільова архітектура (M1–M5)

Суцільні рамки — готове, пунктирні — заплановане. M1 — одразу JSON
BotSpec; RDDL-фронтенд необов'язковий і пізніший (`DESIGN.md` §2 «Боти»).

```mermaid
flowchart LR
    subgraph bots["Боти — M1"]
        rddl["bots/*.rddl<br/>необов'язково, згодом"]:::planned
        botlang["botlang<br/>non-fluents → JSON"]:::planned
        botspec[("bots/*.json — BotSpec<br/>фреймдата + параметри політики")]:::planned
        runtime["duelab.bot<br/>рантайм параметричної політики"]:::planned
        rddl -.-> botlang -.-> botspec --> runtime
    end

    subgraph m0["Готово — M0"]
        core["core<br/>step(state, actions)"]:::done
        viewer["viewer<br/>гра руками"]:::done
    end

    subgraph learn["Навчання — M2–M4"]
        env["envs<br/>gymnasium-обгортка"]:::planned
        enc["енкодер спостережень<br/>єдиний, нормалізований"]:::planned
        reward["пресети винагороди<br/>слабкості · гідний суперник"]:::planned
        agent["агент PPO<br/>stable-baselines3"]:::planned
        analysis["analysis<br/>звіти, метрики, бенчмарк вад"]:::planned
        env --- enc
        env --- reward
        agent <--> env
        env --> analysis
    end

    subgraph unity["Unity — M5"]
        cscore["C#-ядро"]:::planned
        onnx["ONNX-інференс агента"]:::planned
    end

    runtime -- "дії бота" --> core
    botspec -. "той самий JSON" .-> cscore
    core <--> env
    core --> viewer
    core -. "звірка кадр у кадр" .-> cscore
    agent -. "експорт" .-> onnx

    classDef done stroke-width:2px
    classDef planned stroke-dasharray: 5 5
```
