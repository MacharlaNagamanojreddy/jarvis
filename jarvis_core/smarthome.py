"""v0.7 smart home: read and control approved devices through Home Assistant's REST API.

Only entities you list in JARVIS_HA_ENTITIES can be read or controlled, and only through a
fixed set of safe services. The URL and long-lived token come from .env and are never logged.
"""

from __future__ import annotations

import difflib
import json
import re
import urllib.error
import urllib.request

from .config import Config
from .memory import tokens
from .permissions import Reply, Risk
from .tools import ToolError

# What can be done, per domain. Locks, alarms, scripts, automations etc. are deliberately absent.
CONTROL = {
    "light": {"turn_on", "turn_off", "toggle", "brightness"},
    "switch": {"turn_on", "turn_off", "toggle"},
    "fan": {"turn_on", "turn_off", "toggle"},
    "input_boolean": {"turn_on", "turn_off", "toggle"},
    "scene": {"turn_on"},
    "climate": {"set_temperature"},
    "cover": {"open_cover", "close_cover"},
}
READ_ONLY = {"sensor", "binary_sensor", "lock", "weather", "person", "device_tracker", "sun"}
DISCOVER_DOMAINS = set(CONTROL) | READ_ONLY


class HAError(ToolError):
    """Failure with a message that is safe to speak (never contains the token)."""


class HomeAssistant:
    def __init__(self, cfg: Config, opener=None):
        self.cfg = cfg
        self._open = opener or urllib.request.urlopen

    @property
    def configured(self) -> bool:
        return bool(self.cfg.ha_url and self.cfg.ha_token)

    def _request(self, method: str, path: str, body: dict | None = None):
        if not self.configured:
            raise HAError("Home Assistant isn't set up. Add HA_URL and HA_TOKEN to the dot env file.")
        req = urllib.request.Request(
            self.cfg.ha_url + path, method=method,
            data=json.dumps(body).encode() if body is not None else None,
            headers={"Authorization": f"Bearer {self.cfg.ha_token}", "Content-Type": "application/json"},
        )
        try:
            with self._open(req, timeout=self.cfg.ha_timeout_s) as resp:
                return json.loads(resp.read().decode() or "null")
        except urllib.error.HTTPError as e:
            if e.code == 401:
                raise HAError("Home Assistant rejected my access token. Create a new long-lived token.") from None
            if e.code == 404:
                raise HAError("Home Assistant couldn't find that device or service.") from None
            raise HAError(f"Home Assistant returned an error, code {e.code}.") from None
        except (urllib.error.URLError, TimeoutError, OSError):
            raise HAError("I can't reach Home Assistant. Is it running and is HA_URL correct?") from None
        except ValueError:
            raise HAError("Home Assistant sent a reply I couldn't understand.") from None

    def ping(self) -> bool:
        return bool(self._request("GET", "/api/"))

    def states(self) -> list[dict]:
        return self._request("GET", "/api/states") or []

    def state(self, entity_id: str) -> dict:
        return self._request("GET", f"/api/states/{entity_id}")

    def call(self, domain: str, service: str, data: dict) -> list:
        return self._request("POST", f"/api/services/{domain}/{service}", data) or []


def friendly(entity_id: str, state: dict | None = None) -> str:
    if state:
        name = (state.get("attributes") or {}).get("friendly_name")
        if name:
            return name
    return entity_id.split(".", 1)[1].replace("_", " ")


def describe_state(alias: str, entity_id: str, st: dict) -> str:
    domain = entity_id.split(".", 1)[0]
    value, attrs = st.get("state"), st.get("attributes") or {}
    if value in ("unavailable", "unknown"):
        return f"The {alias} is {value}."
    if domain == "climate":
        cur, target = attrs.get("current_temperature"), attrs.get("temperature")
        bits = [f"The {alias} is {value}"]
        if target is not None:
            bits.append(f"set to {target}")
        if cur is not None:
            bits.append(f"currently {cur}")
        return ", ".join(bits) + "."
    if domain == "sensor":
        unit = attrs.get("unit_of_measurement", "")
        return f"The {alias} is {value} {unit}".strip() + "."
    if domain == "binary_sensor":
        cls = attrs.get("device_class")
        words = {"door": ("open", "closed"), "window": ("open", "closed"), "garage_door": ("open", "closed"),
                 "motion": ("detected", "clear"), "occupancy": ("occupied", "clear")}.get(cls, ("on", "off"))
        return f"The {alias} is {words[0] if value == 'on' else words[1]}."
    if domain == "light" and value == "on" and attrs.get("brightness") is not None:
        return f"The {alias} is on at {round(attrs['brightness'] / 255 * 100)} percent."
    if domain == "weather":
        return f"The {alias} is {value}, {attrs.get('temperature', '')} degrees.".replace(" , degrees", "")
    return f"The {alias} is {value}."


class SmartHomeCommands:
    def __init__(self, router, ha: HomeAssistant | None = None):
        self.r = router
        self.ha = ha or HomeAssistant(router.cfg)

    @property
    def entities(self) -> dict[str, str]:
        return self.r.cfg.ha_entities

    # ------------------------------------------------------------------ entity resolution
    def resolve(self, spoken: str) -> tuple[str, str] | str | None:
        """Return (alias, entity_id), the string 'ambiguous:...' if several fit, or None."""
        words = re.sub(r"\b(the|my|a|an|please|in|on)\b", " ", spoken.lower())
        words = re.sub(r"[^a-z0-9 ]", " ", words)
        name = re.sub(r"\s+", " ", words).strip()
        if not name:
            return None
        ents = self.entities
        if name in ents:
            return name, ents[name]

        def norm(s: str) -> set[str]:  # "lights" == "light"
            return {w[:-1] if len(w) > 3 and w.endswith("s") else w for w in re.sub(r"[^a-z0-9 ]", " ", s).split()}

        q = norm(name)
        subset = [a for a in ents if q <= norm(a)]
        if len(subset) == 1:
            return subset[0], ents[subset[0]]
        if len(subset) > 1:
            return "ambiguous:" + " or ".join(sorted(subset)[:3])
        close = difflib.get_close_matches(name, list(ents), n=1, cutoff=0.86)
        return (close[0], ents[close[0]]) if close else None

    # ------------------------------------------------------------------ routing
    def handle(self, text: str, low: str) -> Reply | None:
        configured = self.ha.configured and bool(self.entities)
        r = self.r

        if re.fullmatch(r"(?:what|which)(?: smart home)? devices (?:can you control|do you (?:have|know)|are (?:approved|set up))|"
                        r"list (?:my )?(?:smart home )?devices|what(?:'s| is) in my smart home", low):
            if not self.entities:
                return Reply(self._setup_hint())
            return r._auto("ha_list", lambda: "I can use: " + ", ".join(sorted(self.entities)) + ".")
        if re.fullmatch(r"(?:discover|scan for|find)(?: new)?(?: smart home)? devices|check (?:the )?(?:smart home|home assistant)(?: connection)?", low):
            return r._auto("ha_discover", self._discover)

        # turn on / off / toggle
        m = (re.match(r"^(?:please )?(?:turn|switch) (on|off) (?:the |my )?(.+)$", text, re.I)
             or re.match(r"^(?:please )?(?:turn|switch) (?:the |my )?(.+?) (on|off)$", text, re.I)
             or re.match(r"^(?:please )?(toggle) (?:the |my )?(.+)$", text, re.I))
        if m:
            a, b = m.group(1), m.group(2)
            action, spoken = (a, b) if a.lower() in ("on", "off", "toggle") else (b, a)
            return self._device_action(spoken, {"on": "turn_on", "off": "turn_off", "toggle": "toggle"}[action.lower()], None, strict=True)

        m = re.match(r"^(?:please )?(?:set|dim|brighten|change) (?:the |my )?(.+?)(?: brightness)? to (\d+(?:\.\d+)?)(?: ?%| percent| degrees?)?$", text, re.I)
        if m and configured:
            return self._device_action(m.group(1), "set_value", float(m.group(2)))

        m = re.match(r"^(?:please )?(open|close|raise|lower) (?:the |my )?(.+)$", text, re.I)
        if m and configured:
            resolved = self.resolve(m.group(2))
            if resolved and not isinstance(resolved, str) and resolved[1].startswith("cover."):
                return self._device_action(m.group(2), "open_cover" if m.group(1).lower() in ("open", "raise") else "close_cover", None)

        m = re.match(r"^(?:please )?(?:activate|start|run|trigger|set the)(?: the)? (.+?)(?: scene| mode)?$", text, re.I)
        if m and configured:
            resolved = self.resolve(m.group(1))
            if resolved and not isinstance(resolved, str) and resolved[1].startswith("scene."):
                return self._device_action(m.group(1), "turn_on", None)

        # read state
        m = (re.match(r"^(?:is|are) (?:the |my )?(.+?) (?:on|off|open|closed|locked|unlocked|running|home)$", text, re.I)
             or re.match(r"^(?:what(?:'s| is| are)|how(?:'s| is)|check) (?:the |my )?(.+?)(?: (?:status|state|reading|set to))?$", text, re.I))
        if m and configured:
            resolved = self.resolve(m.group(1))
            if resolved and not isinstance(resolved, str):
                return r._auto("ha_read", lambda: self._read(*resolved), entity=resolved[1])
        return None

    def _setup_hint(self) -> str:
        return ("Smart home isn't set up yet. Add HA_URL, HA_TOKEN and JARVIS_HA_ENTITIES to the dot env file. "
                "The README explains how.")

    # ------------------------------------------------------------------ actions
    def _discover(self) -> str:
        states = self.ha.states()
        approved = set(self.entities.values())
        counts: dict[str, int] = {}
        for st in states:
            eid = st["entity_id"]
            dom = eid.split(".", 1)[0]
            if dom in DISCOVER_DOMAINS and eid not in approved:
                counts[dom] = counts.get(dom, 0) + 1
        self.r.audit.record("ha_discover", "executed", total=len(states), unapproved=sum(counts.values()))
        head = f"Home Assistant is connected with {len(states)} entities. {len(approved)} are approved for me."
        if not counts:
            return head + " There are no other devices to approve."
        listing = ", ".join(f"{n} {d.replace('_', ' ')}{'s' if n != 1 else ''}" for d, n in sorted(counts.items()))
        return (head + f" Not yet approved: {listing}. Run jarvis dot py with the HA discover option to see "
                "their names, then add the ones you want to JARVIS HA ENTITIES.")

    def _read(self, alias: str, entity_id: str) -> str:
        return describe_state(alias, entity_id, self.ha.state(entity_id))

    def _device_action(self, spoken: str, action: str, value: float | None, strict: bool = False) -> Reply | None:
        r, cfg = self.r, self.r.cfg
        if not self.ha.configured or not self.entities:
            return Reply(self._setup_hint()) if strict else None
        resolved = self.resolve(spoken)
        if resolved is None:
            return Reply(f"{spoken} isn't one of my approved devices.") if strict else None
        if isinstance(resolved, str):
            return Reply("Which one: " + resolved.split(":", 1)[1] + "?")
        alias, entity_id = resolved
        domain = entity_id.split(".", 1)[0]
        allowed = CONTROL.get(domain)
        if not allowed:
            r.audit.record("ha_control", "refused", entity=entity_id, reason="domain not controllable")
            return Reply(f"I can read the {alias} but I'm not allowed to control it.")

        service, data, phrase = action, {"entity_id": entity_id}, ""
        if action == "set_value":
            if domain == "light":
                if not 0 <= value <= 100:
                    return Reply("Brightness must be between 0 and 100 percent.")
                action, service = "brightness", "turn_on"
                data["brightness_pct"] = int(value)
                phrase = f"Setting the {alias} to {int(value)} percent."
            elif domain == "climate":
                if not cfg.ha_temp_min <= value <= cfg.ha_temp_max:
                    return Reply(f"I only set temperatures between {cfg.ha_temp_min:g} and {cfg.ha_temp_max:g}.")
                action, service = "set_temperature", "set_temperature"
                data["temperature"] = value
                phrase = f"Setting the {alias} to {value:g} degrees."
            else:
                return Reply(f"I can't set a value on the {alias}.")
        if action not in allowed:
            r.audit.record("ha_control", "refused", entity=entity_id, action=action)
            return Reply(f"I can't do that with the {alias}.")
        if not phrase:
            verb = {"turn_on": "Turning on", "turn_off": "Turning off", "toggle": "Toggling",
                    "open_cover": "Opening", "close_cover": "Closing"}[action]
            phrase = f"{verb} the {alias}." if action != "turn_on" or domain != "scene" else f"Activating {alias}."

        detail = {"entity": entity_id, "service": f"{domain}.{service}",
                  **{k: v for k, v in data.items() if k != "entity_id"}}

        def execute() -> str:
            st = self.ha.state(entity_id)
            if st.get("state") == "unavailable":
                raise HAError(f"The {alias} is unavailable right now.")
            self.ha.call(domain, service, data)
            return phrase

        if cfg.ha_confirm_all or domain in cfg.ha_confirm_domains:
            return r._ask(f"{phrase.rstrip('.')}? Say yes to confirm.", Risk.CONFIRM, execute, "ha_control", **detail)
        return r._auto("ha_control", execute, **detail)


def discover_report(cfg: Config, ha: HomeAssistant | None = None) -> str:
    """Text for `jarvis.py --ha-discover`: connection check plus ready-to-paste entity lines."""
    ha = ha or HomeAssistant(cfg)
    ha.ping()
    lines, used = [], set(cfg.ha_entities)
    for st in sorted(ha.states(), key=lambda s: s["entity_id"]):
        eid = st["entity_id"]
        dom = eid.split(".", 1)[0]
        if dom not in DISCOVER_DOMAINS:
            continue
        name = re.sub(r"[^a-z0-9 ]", "", friendly(eid, st).lower()).strip()
        tag = "control" if dom in CONTROL else "read-only"
        approved = " [approved]" if eid in cfg.ha_entities.values() else ""
        lines.append(f"{name or eid}={eid}   ({tag}){approved}")
    return "\n".join(lines)
