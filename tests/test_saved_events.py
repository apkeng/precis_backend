import pytest

from app import store
from tests.conftest import ingest

URL = "/account/clippings"


@pytest.fixture
def events(client, fake_claude):
    fake_claude.force_new = True
    return [
        ingest(client).event_id,
        ingest(client, title="RBI holds the repo rate", text="The RBI kept the repo rate unchanged.").event_id,
    ]


def ids(resp):
    assert resp.status_code == 200, resp.text
    return [c["event"]["id"] for c in resp.json()["clippings"]]


def test_saving_needs_a_sign_in(client, signed_in, events):
    for headers in ({}, signed_in("expired")):
        assert client.get(URL, headers=headers).status_code == 401
        assert client.put(f"{URL}/{events[0]}", json={}, headers=headers).status_code == 401
        assert client.delete(f"{URL}/{events[0]}", headers=headers).status_code == 401


def test_save_note_and_remove(client, reader, events):
    assert ids(client.get(URL, headers=reader)) == []
    saved = client.put(f"{URL}/{events[0]}", json={}, headers=reader).json()
    assert saved["event"]["id"] == events[0] and saved["event"]["clippingCount"] == 1
    assert saved["note"] == ""
    client.put(f"{URL}/{events[1]}", json={"note": "MPC has six members"}, headers=reader)
    assert ids(client.get(URL, headers=reader)) == [events[1], events[0]]

    # Saved again from another browser: the note and the order stay.
    again = client.put(f"{URL}/{events[1]}", json={}, headers=reader).json()
    assert again["note"] == "MPC has six members"
    client.put(f"{URL}/{events[0]}", json={"note": "Sendai"}, headers=reader)
    assert ids(client.get(URL, headers=reader)) == [events[1], events[0]]
    # An empty note clears it.
    assert client.put(f"{URL}/{events[0]}", json={"note": ""}, headers=reader).json()["note"] == ""

    assert ids(client.delete(f"{URL}/{events[1]}", headers=reader)) == [events[0]]
    assert ids(client.delete(f"{URL}/{events[1]}", headers=reader)) == [events[0]]  # already gone


def test_readers_only_reach_their_own(client, signed_in, events):
    asha, ravi = signed_in("asha@gmail.com"), signed_in("ravi@gmail.com")
    client.put(f"{URL}/{events[0]}", json={"note": "Asha's"}, headers=asha)
    assert ids(client.get(URL, headers=ravi)) == []
    client.put(f"{URL}/{events[0]}", json={"note": "Ravi's"}, headers=ravi)
    client.delete(f"{URL}/{events[0]}", headers=ravi)
    assert client.get(URL, headers=asha).json()["clippings"][0]["note"] == "Asha's"


def test_unknown_event_and_overlong_note(client, reader, events):
    assert client.put(f"{URL}/nope", json={}, headers=reader).status_code == 404
    assert client.put(f"{URL}/{events[0]}", json={"note": "x" * 5001}, headers=reader).status_code == 422
    assert ids(client.get(URL, headers=reader)) == []


def test_table_is_added_to_an_existing_database(client, reader, events):
    with store._conn() as c:
        c.execute("DROP TABLE saved_events")
    store._initialized_paths.clear()
    assert ids(client.get(URL, headers=reader)) == []
