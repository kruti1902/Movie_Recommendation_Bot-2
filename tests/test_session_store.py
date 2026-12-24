import json

from app.chatbot import session_store


class FakeRedis:
    def __init__(self):
        self.data = {}
        self.expiry = {}

    def get(self, key):
        return self.data.get(key)

    def setex(self, key, ttl, value):
        self.data[key] = value
        self.expiry[key] = ttl
        return True

    def delete(self, key):
        existed = key in self.data
        self.data.pop(key, None)
        self.expiry.pop(key, None)
        return int(existed)


def test_save_and_get_session(monkeypatch):
    fake = FakeRedis()
    monkeypatch.setattr(session_store, "redis_client", fake)

    context = {"mood": "happy", "last_query": "funny movies"}

    assert session_store.save_session("test-1", context) is True
    assert session_store.get_session("test-1") == context


def test_session_uses_seven_day_expiry(monkeypatch):
    fake = FakeRedis()
    monkeypatch.setattr(session_store, "redis_client", fake)

    session_store.save_session("test-2", {"mood": "sad"})

    key = "feelflix:conversation:test-2"
    assert fake.expiry[key] == 7 * 24 * 60 * 60


def test_delete_session(monkeypatch):
    fake = FakeRedis()
    monkeypatch.setattr(session_store, "redis_client", fake)

    session_store.save_session("test-3", {"mood": "happy"})

    assert session_store.delete_session("test-3") is True
    assert session_store.get_session("test-3") is None


def test_get_missing_session(monkeypatch):
    fake = FakeRedis()
    monkeypatch.setattr(session_store, "redis_client", fake)

    assert session_store.get_session("missing") is None


def test_save_rejects_non_dictionary(monkeypatch):
    fake = FakeRedis()
    monkeypatch.setattr(session_store, "redis_client", fake)

    assert session_store.save_session("test-4", ["not", "a", "dict"]) is False


def test_get_invalid_json(monkeypatch):
    fake = FakeRedis()
    monkeypatch.setattr(session_store, "redis_client", fake)

    fake.data["feelflix:conversation:test-5"] = "{invalid json"

    assert session_store.get_session("test-5") is None
