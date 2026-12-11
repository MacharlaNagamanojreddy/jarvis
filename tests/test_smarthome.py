import http.server
import json
import threading

import pytest

from conftest import make_router
from jarvis_core.config import Config, parse_ha_entities
from jarvis_core.smarthome import HAError, HomeAssistant, describe_state, discover_report
from jarvis_core.tools import clean_env

TOKEN = "ha-test-token-SECRET-123"


class FakeHA(http.server.BaseHTTPRequestHandler):
    states: dict = {}
    calls: list = []

    def log_message(self, *a): pass

    def _send(self, code, body):
        data = json.dumps(body).encode()
        self.send_response(code)
        self.send_header("Content-Type", "application/json")
        self.end_headers()
        self.wfile.write(data)

    def _authed(self):
        if self.headers.get("Authorization") != f"Bearer {TOKEN}":
            self._send(401, {"message": "401: Unauthorized"})
            return False
        return True

    def do_GET(self):
        if not self._authed():
            return
        if self.path == "/api/":
            return self._send(200, {"message": "API running."})
        if self.path == "/api/states":
            return self._send(200, list(self.states.values()))
        eid = self.path.removeprefix("/api/states/")
        return self._send(200, self.states[eid]) if eid in self.states else self._send(404, {"message": "Entity not found."})

    def do_POST(self):
        if not self._authed():
            return
        body = json.loads(self.rfile.read(int(self.headers.get("Content-Length", 0))) or b"{}")
        _, _, domain, service = self.path.split("/")[1:5] if self.path.count("/") == 4 else (None,) * 4
        eid = body.get("entity_id")
        if eid not in self.states:
            return self._send(404, {"message": "not found"})
        self.calls.append((domain, service, body))
        st = self.states[eid]
        if service == "turn_on":
            st["state"] = "on"
            if "brightness_pct" in body:
                st["attributes"]["brightness"] = round(body["brightness_pct"] * 2.55)
        elif service == "turn_off":
            st["state"] = "off"
        elif service == "toggle":
            st["state"] = "off" if st["state"] == "on" else "on"
        elif service == "open_cover":
            st["state"] = "open"
        elif service == "close_cover":
            st["state"] = "closed"
        elif service == "set_temperature":
            st["attributes"]["temperature"] = body["temperature"]
        self._send(200, [st])


def S(eid, state, **attrs):
    return {"entity_id": eid, "state": state, "attributes": attrs}


@pytest.fixture
def ha_server():
    FakeHA.calls = []
    FakeHA.states = {s["entity_id"]: s for s in [
        S("light.desk_lamp", "off", friendly_name="Desk Lamp"),
        S("light.bedroom_light", "on", brightness=128, friendly_name="Bedroom Light"),
        S("light.kitchen_light", "off"),
        S("fan.bedroom_fan", "off"),
        S("scene.movie_time", "scening"),
        S("climate.living_room", "heat", temperature=21, current_temperature=19.5),
        S("cover.garage_door", "closed", friendly_name="Garage Door"),
        S("lock.front_door", "locked"),
        S("sensor.living_room_temperature", "21.5", unit_of_measurement="°C"),
        S("binary_sensor.front_window", "on", device_class="window"),
        S("light.broken", "unavailable"),
        S("script.wipe_everything", "off"),
        S("light.not_approved", "off", friendly_name="Secret Light"),
        S("device_tracker.phone", "home"),
    ]}
    srv = http.server.HTTPServer(("127.0.0.1", 0), FakeHA)
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    yield f"http://127.0.0.1:{srv.server_address[1]}"
    srv.shutdown()


ENTITIES = ("desk light=light.desk_lamp;bedroom light=light.bedroom_light;fan=fan.bedroom_fan;"
            "movie=scene.movie_time;thermostat=climate.living_room;garage door=cover.garage_door;"
            "front door=lock.front_door;living room temperature=sensor.living_room_temperature;"
            "front window=binary_sensor.front_window;broken light=light.broken;"
            "wipe everything=script.wipe_everything")


@pytest.fixture
def home(cfg, ha_server):
    cfg.ha_url, cfg.ha_token = ha_server, TOKEN
    cfg.ha_entities = parse_ha_entities(ENTITIES)
    router, client, audit, runner = make_router(cfg)
    return router, audit, cfg


def say(router, text):
    return router.handle(text)


def states():
    return FakeHA.states


# ------------------------------------------------------------------ config
def test_entity_parsing_and_secrets_stay_out_of_repr(cfg):
    ents = parse_ha_entities("Desk Light = light.desk ; bad=NOT AN ENTITY; fan=fan.x;noequals")
    assert ents == {"desk light": "light.desk", "fan": "fan.x"}
    c = Config.from_env({"HA_URL": "http://ha.local:8123/", "HA_TOKEN": TOKEN, "OLLAMA_API_KEY": "olk-secret",
                         "JARVIS_DATA_DIR": str(cfg.data_dir), "HA_CONFIRM_DOMAINS": "lock,cover"})
    assert c.ha_url == "http://ha.local:8123" and c.ha_confirm_domains == {"lock", "cover"}
    assert TOKEN not in repr(c) and "olk-secret" not in repr(c)


def test_token_is_stripped_from_child_process_environment(monkeypatch):
    monkeypatch.setenv("HA_TOKEN", TOKEN)
    assert "HA_TOKEN" not in clean_env()


# ------------------------------------------------------------------ client
def test_client_basics_and_friendly_errors(cfg, ha_server):
    cfg.ha_url, cfg.ha_token = ha_server, TOKEN
    ha = HomeAssistant(cfg)
    assert ha.ping() and len(ha.states()) == 14 and ha.state("light.desk_lamp")["state"] == "off"
    with pytest.raises(HAError, match="couldn't find"):
        ha.state("light.nope")
    cfg.ha_token = "wrong"
    with pytest.raises(HAError) as e:
        HomeAssistant(cfg).ping()
    assert "rejected my access token" in str(e.value) and "wrong" not in str(e.value) and TOKEN not in str(e.value)
    cfg.ha_url = "http://127.0.0.1:9"        # nothing listens here
    with pytest.raises(HAError, match="can't reach Home Assistant"):
        HomeAssistant(cfg).ping()
    cfg.ha_url = ""
    with pytest.raises(HAError, match="isn't set up"):
        HomeAssistant(cfg).ping()


# ------------------------------------------------------------------ voice control
def test_turn_on_off_toggle(home):
    router, audit, _ = home
    assert say(router, "Turn on the desk light").text == "Turning on the desk light."
    assert states()["light.desk_lamp"]["state"] == "on"
    assert say(router, "turn the desk light off").text == "Turning off the desk light."
    assert states()["light.desk_lamp"]["state"] == "off"
    say(router, "toggle the desk light")
    assert states()["light.desk_lamp"]["state"] == "on"
    say(router, "switch off the fan")                      # off needs no confirmation for lights/fans
    assert FakeHA.calls[-1][:2] == ("fan", "turn_off")


def test_read_state(home):
    router, *_ = home
    assert say(router, "is the desk light on").text == "The desk light is off."
    assert say(router, "what's the bedroom light").text == "The bedroom light is on at 50 percent."
    assert say(router, "what's the living room temperature").text == "The living room temperature is 21.5 °C."
    assert say(router, "is the front door locked").text == "The front door is locked."
    assert say(router, "what's the thermostat").text == "The thermostat is heat, set to 21, currently 19.5."
    assert say(router, "is the front window open").text == "The front window is open."
    assert say(router, "check the broken light").text == "The broken light is unavailable."
    assert FakeHA.calls == []                              # reading never changes anything


def test_brightness_and_validation(home):
    router, *_ = home
    assert say(router, "set the desk light to 40 percent").text == "Setting the desk light to 40 percent."
    assert FakeHA.calls[-1] == ("light", "turn_on", {"entity_id": "light.desk_lamp", "brightness_pct": 40})
    n = len(FakeHA.calls)
    assert "between 0 and 100" in say(router, "dim the desk light to 150 percent").text
    assert len(FakeHA.calls) == n


def test_climate_and_cover_need_confirmation_and_bounds(home):
    router, audit, _ = home
    r = say(router, "set the thermostat to 23 degrees")
    assert "Setting the thermostat to 23 degrees? Say yes" in r.text and FakeHA.calls == []
    assert say(router, "yes").text == "Setting the thermostat to 23 degrees."
    assert states()["climate.living_room"]["attributes"]["temperature"] == 23
    assert "between 10 and 30" in say(router, "set the thermostat to 45").text
    assert "between 10 and 30" in say(router, "set the thermostat to 2").text

    assert "Opening the garage door? Say yes" in say(router, "open the garage door").text
    assert say(router, "no").text == "Okay, cancelled." and states()["cover.garage_door"]["state"] == "closed"
    say(router, "open the garage door")
    say(router, "yes")
    assert states()["cover.garage_door"]["state"] == "open"
    say(router, "close the garage")
    say(router, "yes")
    assert states()["cover.garage_door"]["state"] == "closed"
    assert any(e["action"] == "ha_control" and e["outcome"] == "confirmation_requested" for e in audit.tail(30))


def test_confirm_all_option(home):
    router, _, cfg = home
    cfg.ha_confirm_all = True
    assert "Say yes" in say(router, "turn on the desk light").text and FakeHA.calls == []


def test_locks_scripts_and_unapproved_devices_cannot_be_controlled(home):
    router, audit, _ = home
    assert "not allowed to control" in say(router, "turn on the front door").text
    assert "not allowed to control" in say(router, "turn on the wipe everything").text
    assert "isn't one of my approved devices" in say(router, "turn off the secret light").text
    assert "isn't one of my approved devices" in say(router, "turn on the oven").text
    assert FakeHA.calls == [] and states()["light.not_approved"]["state"] == "off"
    assert say(router, "is the secret light on") is None       # not approved: not even readable
    assert any(e["action"] == "ha_control" and e["outcome"] == "refused" for e in audit.tail())


def test_ambiguity_plurals_and_unavailable(home):
    router, *_ = home
    r = say(router, "turn on the light")
    assert r.text.startswith("Which one:") and "bedroom light" in r.text and "desk light" in r.text
    assert FakeHA.calls == []
    say(router, "turn off the bedroom lights")                 # plural resolves
    assert states()["light.bedroom_light"]["state"] == "off"
    assert "unavailable right now" in say(router, "turn on the broken light").text


def test_scene_activation(home):
    router, *_ = home
    assert say(router, "activate the movie scene").text == "Activating movie."
    assert FakeHA.calls[-1][:2] == ("scene", "turn_on")
    assert say(router, "start spotify") is not None             # still the app command, not a scene


def test_other_commands_are_not_hijacked(home):
    router, client, *_ = (home[0], None)
    assert say(router, "what is machine learning") is None
    assert "live information" in say(router, "what's the weather like").text
    r = say(router, "open VS Code")
    assert "Visual Studio Code" in r.text or "only supported" in r.text   # app command, not smart home


def test_list_and_discover(home, ha_server):
    router, audit, cfg = home
    assert "desk light" in say(router, "what devices can you control").text
    d = say(router, "discover devices").text
    assert "connected with 14 entities" in d and "11 are approved" in d and "2 lights" in d
    report = discover_report(cfg)
    assert "secret light=light.not_approved   (control)" in report
    assert "desk lamp=light.desk_lamp   (control) [approved]" in report
    assert "phone=device_tracker.phone" in report and "(read-only)" in report


def test_not_configured_and_ha_down(cfg):
    router, *_ = make_router(cfg)
    assert "isn't set up yet" in say(router, "turn on the desk light").text
    assert "isn't set up yet" in say(router, "list my devices").text
    assert say(router, "is the desk light on") is None
    cfg.ha_url, cfg.ha_token = "http://127.0.0.1:9", TOKEN
    cfg.ha_entities = parse_ha_entities("desk light=light.desk_lamp")
    r = say(router, "turn on the desk light")
    assert "can't reach Home Assistant" in r.text and TOKEN not in r.text


def test_audit_log_never_contains_the_token(home):
    router, audit, cfg = home
    say(router, "turn on the desk light")
    say(router, "set the thermostat to 22")
    say(router, "yes")
    cfg.ha_token = "bad"
    say(router, "turn off the desk light")
    log = cfg.audit_path.read_text()
    assert TOKEN not in log and "bad" not in log.replace("bad light", "")
    e = [x for x in audit.tail(30) if x["action"] == "ha_control" and x["outcome"] == "executed"][0]
    assert e["entity"] == "light.desk_lamp" and e["service"] == "light.turn_on"


def test_describe_state_units():
    assert describe_state("heater", "switch.heater", S("switch.heater", "on")) == "The heater is on."
    assert describe_state("door", "binary_sensor.d", S("x", "off", device_class="door")) == "The door is closed."
    assert describe_state("hall", "binary_sensor.m", S("x", "on", device_class="motion")) == "The hall is detected."
