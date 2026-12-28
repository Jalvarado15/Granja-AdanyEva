"""Granja Adán y Eva: simulación por turnos (MVP). Solo librería estándar.

Uso:  python sim.py [--root RUTA] [--mode mock|llm]

Supuestos (los JSON no los definen):
- Estados en escala 0..100. 'hambre' alta = más hambre.
- No existe la acción 'comer': con hambre >= hambre_critica, el agente come
  1 de comida automáticamente al empezar su turno.
- max_compartir_por_tick: unidades de comida compartidas entre todos por tick.
"""
from __future__ import annotations

import argparse
import json
import random
import sys
from collections import Counter
from datetime import datetime
from pathlib import Path
from typing import Any, Optional

Agent = dict[str, Any]
Event = dict[str, Any]

ACTIONS = {"buscar_recurso", "compartir", "descansar", "conversar", "aislarse"}
STATS = ("energia", "hambre", "animo", "relacion_con_otros")

# Balance del mundo
HUNGER_PER_TICK = 5
MEAL_RELIEF = 15
SHARE_RELIEF = 10
SEARCH_SPACE_COST = 3
SPACE_REGEN = 1

AUTONOMY_DEFAULTS = {
    "umbral_iniciativa": 60,
    "cooldown_accion": 2,  # turnos en que una acción usada queda bloqueada
    "prob_cambio_rumbo": 0.25,
    "ventana_memoria": 6,
}

DECAY_DEFAULTS = {
    "animo_por_tick": 0,
    "relacion_sin_interaccion": 0,
    "extra_aislarse_relacion": 0,
}

ZONE_REGEN_DEFAULTS = {
    "espacio_por_tick": SPACE_REGEN,
    "comida_cosecha_min": 1,
    "comida_cosecha_max": 3,
}

EVENTS_CHANCE_DEFAULTS = {
    "prob_evento": 0.0,
    "lluvia_delta_espacio": -5,
    "abundancia_delta_comida": 2,
}


def load_json(path: Path) -> Any:
    """Lee un JSON (tolera BOM de Windows) o termina con un mensaje claro."""
    if not path.is_file():
        sys.exit(f"ERROR: falta el archivo requerido: {path}")
    try:
        return json.loads(path.read_text(encoding="utf-8-sig"))
    except (OSError, UnicodeError, json.JSONDecodeError) as exc:
        sys.exit(f"ERROR: no se pudo leer {path}: {exc}")


def load_config(root: Path) -> tuple[dict[str, Any], list[Agent]]:
    rules_path = root / "world_rules.json"
    agents_path = root / "profiles" / "agents.json"
    world, agents = load_json(rules_path), load_json(agents_path)

    need = ("ticks", "seed", "world_resources", "actions", "hard_rules")
    if not isinstance(world, dict) or any(k not in world for k in need):
        sys.exit(f"ERROR: {rules_path} debe contener las claves {', '.join(need)}")
    if any(k not in world["world_resources"] for k in ("comida", "energia_espacio")):
        sys.exit(f"ERROR: {rules_path}: faltan 'comida' o 'energia_espacio'")
    unknown = set(world["actions"]) - ACTIONS
    if unknown or not world["actions"]:
        sys.exit(f"ERROR: {rules_path}: acciones vacías o sin implementar: {sorted(unknown)}")

    fields = ("id", "nombre", "rasgos", "objetivo", "estilo_social", "estado", "preferencias")
    if not isinstance(agents, list) or not agents:
        sys.exit(f"ERROR: {agents_path} debe ser una lista de agentes no vacía")
    for a in agents:
        if any(k not in a for k in fields) or any(s not in a["estado"] for s in STATS):
            sys.exit(f"ERROR: {agents_path}: agente incompleto: {a.get('id', '?')}")
        auto, memory = a.get("autonomia", {}), a.get("memoria", [])
        if not isinstance(auto, dict) or not isinstance(memory, list):
            sys.exit(f"ERROR: {agents_path}: 'autonomia' o 'memoria' inválida: {a['id']}")
        a["autonomia"] = {**AUTONOMY_DEFAULTS, **auto}
        a["memoria"] = list(memory)
    return world, agents


def clamp(value: float) -> int:
    return int(max(0, min(100, round(value))))


def change(agent: Agent, **deltas: int) -> None:
    for key, delta in deltas.items():
        agent["estado"][key] = clamp(agent["estado"][key] + delta)


def allowed_actions(
    agent: Agent, world: dict[str, Any], res: dict[str, int], shared: int
) -> tuple[list[str], Optional[str]]:
    """Aplica las hard_rules. Devuelve (candidatas, motivo si es forzada)."""
    rules, actions = world["hard_rules"], list(world["actions"])
    state = agent["estado"]

    # La energía va primero: agotado no puede salir a buscar
    if state["energia"] <= rules.get("energia_critica", 0) and "descansar" in actions:
        return ["descansar"], "energia_critica"

    if "buscar_recurso" in actions:
        if res["comida"] <= 0 and rules.get("forzar_supervivencia_si_comida_cero", False):
            return ["buscar_recurso"], "comida_cero"
        if res["comida"] <= 0 and state["hambre"] >= rules.get("hambre_critica", 101):
            return ["buscar_recurso"], "hambre_critica"

    limit = rules.get("max_compartir_por_tick", 10**9)
    if res["comida"] <= 0 or shared >= limit:
        actions = [a for a in actions if a != "compartir"]
    return actions or ["descansar"], None


def apply_cooldown(agent: Agent, candidates: list[str]) -> list[str]:
    """Quita las acciones recientes; si no queda ninguna, devuelve todas."""
    turns = int(agent["autonomia"]["cooldown_accion"])
    if turns <= 0:
        return candidates
    recent = {m.get("action") for m in agent["memoria"][-turns:]}
    return [a for a in candidates if a not in recent] or candidates


def summarize_memory(agent: Agent) -> dict[str, Any]:
    memory = agent["memoria"]
    return {
        "eventos": len(memory),
        "acciones": dict(Counter(m.get("action") for m in memory)),
        "delta_animo": sum(m.get("delta_animo", 0) for m in memory),
        "delta_relacion": sum(m.get("delta_relacion", 0) for m in memory),
        "recientes": memory[-3:],
    }


def remember(agent: Agent, entry: dict[str, Any]) -> None:
    """Guarda el episodio y recorta a ventana_memoria."""
    window = max(0, int(agent["autonomia"]["ventana_memoria"]))
    memory = agent["memoria"] + [entry]
    agent["memoria"] = memory[-window:] if window else []


def score_action(
    action: str,
    agent: Agent,
    res: dict[str, int],
    other: Optional[Agent],
    last: Optional[Event],
) -> float:
    """Heurística mock: (necesidad + personalidad + reacción) * preferencia."""
    s = agent["estado"]
    tired, hungry = 100 - s["energia"], s["hambre"]
    lonely, sad = 100 - s["relacion_con_otros"], 100 - s["animo"]
    scarcity = max(0, 8 - res["comida"]) * 10

    score = {
        "buscar_recurso": 20 + scarcity + hungry * 0.5 - tired * 0.3,
        "descansar": 5 + tired * 1.1,
        "conversar": 15 + lonely * 0.5 + sad * 0.3,
        "compartir": 10 + lonely * 0.3 + (other["estado"]["hambre"] if other else 0) * 0.5 - scarcity,
        "aislarse": 5 + tired * 0.4 + sad * 0.2,
    }[action]

    # Personalidad: rasgos, objetivo y estilo social
    traits = set(agent["rasgos"])
    goal = agent["objetivo"].lower()
    style = agent["estilo_social"].lower()
    if action == "buscar_recurso":
        score += 6 * len(traits & {"curioso", "pragmático"}) + 6 * ("recursos" in goal)
    elif action in ("conversar", "compartir"):
        score += 6 * len(traits & {"empática", "directo"}) + 6 * ("vínculos" in goal)
        score += 4 * style.startswith(("abierto", "colaborativo"))
    elif action == "aislarse":
        score += 6 * ("observadora" in traits) + 3 * ("cauto" in style or "selectivo" in style)

    # Reacción al último evento del otro agente
    previous = last["action"] if last else None
    if previous == "compartir" and action in ("compartir", "conversar"):
        score += 12  # reciprocidad
    elif previous == "conversar" and action == "conversar":
        score += 8
    elif previous == "aislarse" and action == "conversar":
        score -= 10  # dar espacio
    elif previous == "descansar" and action == "buscar_recurso":
        score += 8  # cubrir al otro

    return max(score, 1.0) * float(agent["preferencias"].get(action, 1.0))


def decide_action_mock(
    agent: Agent,
    candidates: list[str],
    res: dict[str, int],
    other: Optional[Agent],
    last: Optional[Event],
    rng: random.Random,
) -> tuple[str, bool]:
    """Elige por puntuación; con iniciativa puede cambiar de rumbo.

    Devuelve (acción, cambió_de_rumbo).
    """
    scores = {
        a: score_action(a, agent, res, other, last) * rng.uniform(0.75, 1.25)
        for a in candidates
    }
    best = max(scores, key=scores.__getitem__)
    auto = agent["autonomia"]
    initiative = (agent["estado"]["energia"] + agent["estado"]["animo"]) / 2
    if (
        len(scores) > 1
        and initiative >= auto["umbral_iniciativa"]
        and rng.random() < auto["prob_cambio_rumbo"]
    ):
        rest = [a for a in candidates if a != best]
        return rng.choices(rest, weights=[scores[a] for a in rest])[0], True
    return best, False


def decide_action_llm_stub(context: dict[str, Any], candidates: list[str]) -> Optional[str]:
    """Punto de enchufe para un LLM (sin red).

    context: {"tick", "agent", "world_resources", "hard_rules",
              "last_other_event", "memory_summary"}
    memory_summary: {"eventos", "acciones", "delta_animo", "delta_relacion", "recientes"}
    candidates: acciones que ya cumplen hard_rules y cooldown.

    Implementación futura: enviar ambos como JSON a la API (con urllib.request,
    clave en una variable de entorno y timeout) y devolver el nombre de la acción.
    Si devuelve None o algo fuera de candidates, se usa la decisión mock.
    """
    _memory_summary = context.get("memory_summary", {})  # disponible para el prompt
    return None


def apply_action(
    action: str,
    agent: Agent,
    other: Optional[Agent],
    res: dict[str, int],
    rng: random.Random,
    zone_regen: Optional[dict[str, Any]] = None,
) -> str:
    """Actualiza estados y recursos; devuelve el resultado en texto."""
    regen = {**ZONE_REGEN_DEFAULTS, **(zone_regen or {})}
    if action == "buscar_recurso":
        low = max(0, int(regen["comida_cosecha_min"]))
        high = max(low, int(regen["comida_cosecha_max"]))
        found = rng.randint(low, high) if res["energia_espacio"] >= SEARCH_SPACE_COST else 0
        res["energia_espacio"] = max(0, res["energia_espacio"] - SEARCH_SPACE_COST)
        res["comida"] += found
        change(agent, energia=-12, animo=2 if found else -5)
        return f"encontró {found} de comida"
    if action == "compartir":
        res["comida"] -= 1
        change(agent, energia=-3, animo=5, relacion_con_otros=6)
        if other:
            change(other, hambre=-SHARE_RELIEF, animo=4, relacion_con_otros=4)
            return f"compartió 1 de comida con {other['nombre']}"
        return "compartió 1 de comida"
    if action == "descansar":
        change(agent, energia=25)
        return "recuperó energía"
    if action == "conversar":
        change(agent, energia=-4, animo=6, relacion_con_otros=4)
        if other:
            change(other, animo=3, relacion_con_otros=3)
            return f"conversó con {other['nombre']}"
        return "habló en voz alta"
    change(agent, energia=8, animo=-2, relacion_con_otros=-4)  # aislarse
    return "se apartó un rato"


def apply_decay(agent: Agent, action: str, decay_cfg: dict[str, Any]) -> None:
    """Aplica desgaste pasivo al cierre del turno de cada agente."""
    social = action in ("conversar", "compartir")
    animo_decay = int(decay_cfg.get("animo_por_tick", 0))
    rel_decay = int(decay_cfg.get("relacion_sin_interaccion", 0))
    extra_iso = int(decay_cfg.get("extra_aislarse_relacion", 0))

    deltas: dict[str, int] = {}
    if not social and animo_decay > 0:
        deltas["animo"] = -animo_decay
    rel_loss = 0
    if not social and rel_decay > 0:
        rel_loss += rel_decay
    if action == "aislarse" and extra_iso > 0:
        rel_loss += extra_iso
    if rel_loss > 0:
        deltas["relacion_con_otros"] = -rel_loss
    if deltas:
        change(agent, **deltas)


def roll_world_event(
    res: dict[str, int],
    space_max: int,
    events_cfg: dict[str, Any],
    rng: random.Random,
) -> Optional[dict[str, Any]]:
    """Evalúa un evento de entorno al final del tick."""
    prob = float(events_cfg.get("prob_evento", 0.0))
    if prob <= 0 or rng.random() >= prob:
        return None
    if rng.random() < 0.5:
        delta = int(events_cfg.get("lluvia_delta_espacio", -5))
        res["energia_espacio"] = max(0, min(space_max, res["energia_espacio"] + delta))
        return {"type": "lluvia", "resource": "energia_espacio", "delta": delta}
    delta = int(events_cfg.get("abundancia_delta_comida", 2))
    res["comida"] = max(0, res["comida"] + delta)
    return {"type": "abundancia", "resource": "comida", "delta": delta}


def run(world: dict[str, Any], agents: list[Agent], log_path: Path, mode: str) -> Counter:
    rng = random.Random(world["seed"])
    res: dict[str, int] = dict(world["world_resources"])
    space_max = res["energia_espacio"]
    decay_cfg = {**DECAY_DEFAULTS, **(world.get("decay") or {})}
    zone_regen_cfg = {**ZONE_REGEN_DEFAULTS, **(world.get("zone_regen") or {})}
    events_cfg = {**EVENTS_CHANCE_DEFAULTS, **(world.get("events_chance") or {})}
    history: list[Event] = []
    stats: Counter = Counter()

    with log_path.open("x", encoding="utf-8") as log:
        for tick in range(1, int(world["ticks"]) + 1):
            shared, events = 0, []
            for agent in agents:
                others = [a for a in agents if a["id"] != agent["id"]]
                last = next((e for e in reversed(history) if e["agent"] != agent["id"]), None)
                # El otro: quien generó el último evento, o el primero disponible
                other = next(
                    (a for a in others if last and a["id"] == last["agent"]),
                    others[0] if others else None,
                )

                # Metabolismo y comida automática
                change(agent, hambre=HUNGER_PER_TICK)
                ate = (
                    agent["estado"]["hambre"] >= world["hard_rules"].get("hambre_critica", 101)
                    and res["comida"] > 0
                )
                if ate:
                    res["comida"] -= 1
                    change(agent, hambre=-MEAL_RELIEF)
                    stats["comidas"] += 1

                candidates, forced = allowed_actions(agent, world, res, shared)
                if not forced:
                    candidates = apply_cooldown(agent, candidates)
                action, changed = None, False
                if mode == "llm" and not forced:
                    context = {
                        "tick": tick, "agent": agent, "world_resources": res,
                        "hard_rules": world["hard_rules"], "last_other_event": last,
                        "memory_summary": summarize_memory(agent),
                    }
                    action = decide_action_llm_stub(context, candidates)
                if action not in candidates:
                    action, changed = decide_action_mock(
                        agent, candidates, res, other, last, rng
                    )

                before = dict(agent["estado"])
                result = apply_action(action, agent, other, res, rng, zone_regen_cfg)
                apply_decay(agent, action, decay_cfg)
                social = action in ("compartir", "conversar")
                episode = {
                    "tick": tick,
                    "action": action,
                    "other": other["id"] if social and other else None,
                    "delta_animo": agent["estado"]["animo"] - before["animo"],
                    "delta_relacion": (
                        agent["estado"]["relacion_con_otros"] - before["relacion_con_otros"]
                    ),
                }
                remember(agent, episode)
                stats["cambios_rumbo"] += changed
                shared += action == "compartir"
                stats[(agent["id"], action)] += 1
                stats["forzadas"] += bool(forced)

                event: Event = {
                    "agent": agent["id"], "action": action, "forced": forced,
                    "ate": ate, "result": result, "cambio_rumbo": changed, "memoria": episode,
                }
                events.append(event)
                history.append(event)

            space_regen = int(zone_regen_cfg.get("espacio_por_tick", SPACE_REGEN))
            res["energia_espacio"] = min(space_max, res["energia_espacio"] + space_regen)
            world_event = roll_world_event(res, space_max, events_cfg, rng)
            if world_event:
                stats["eventos_mundo"] += 1

            record = {
                "tick": tick,
                "events": events,
                "world_event": world_event,
                "world_resources": res,
                "states": {a["id"]: a["estado"] for a in agents},
            }
            log.write(json.dumps(record, ensure_ascii=False) + "\n")

    stats["comida_final"] = res["comida"]
    stats["espacio_final"] = res["energia_espacio"]
    return stats


def main() -> None:
    for stream in (sys.stdout, sys.stderr):  # consolas Windows sin UTF-8
        if hasattr(stream, "reconfigure"):
            stream.reconfigure(errors="replace")

    parser = argparse.ArgumentParser(description="Simulación Granja Adán y Eva")
    parser.add_argument("--root", type=Path, default=Path(__file__).resolve().parent)
    parser.add_argument("--mode", choices=("mock", "llm"), default="mock")
    args = parser.parse_args()

    world, agents = load_config(args.root)
    log_dir = args.root / "logs"
    log_dir.mkdir(exist_ok=True)
    log_path = log_dir / f"run_{datetime.now():%Y%m%d_%H%M%S}.jsonl"
    if log_path.exists():
        sys.exit(f"ERROR: ya existe {log_path}; espera un segundo y repite")

    stats = run(world, agents, log_path, args.mode)

    print(f"Simulación: {world['ticks']} ticks, seed {world['seed']}, modo {args.mode}")
    print(f"Comida final: {stats['comida_final']} | Energía del espacio: {stats['espacio_final']}")
    print(f"Comidas: {stats['comidas']} | Acciones forzadas: {stats['forzadas']}")
    print(f"Cambios de rumbo: {stats['cambios_rumbo']} | Eventos del mundo: {stats['eventos_mundo']}")
    for a in agents:
        done = ", ".join(f"{x}={stats[(a['id'], x)]}" for x in world["actions"])
        state = ", ".join(f"{k}={v}" for k, v in a["estado"].items())
        print(f"{a['nombre']}: {state}\n  {done}")
    print(f"Log: {log_path}")


if __name__ == "__main__":
    main()