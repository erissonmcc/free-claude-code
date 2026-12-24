import pytest
from free_claude_code.api.admin_cache import AdminNoStoreMiddleware


@pytest.mark.asyncio
@pytest.mark.parametrize('path,close', [
    ('/admin/api/code/sessions/session/turns', True),
    ('/admin/api/code/sessions/session/stop', True),
    ('/admin/api/code/sessions/session', True),
    ('/admin/api/code/events', False),
    ('/v1/messages', False),
])
async def test_code_commands_close_connection_without_changing_streams(path, close):
    sent = []
    async def app(scope, receive, send):
        await send({'type': 'http.response.start', 'status': 200, 'headers': []})
        await send({'type': 'http.response.body', 'body': b'{}'})
    async def receive():
        return {'type': 'http.request', 'body': b''}
    async def send(message):
        sent.append(message)
    await AdminNoStoreMiddleware(app)({'type': 'http', 'path': path}, receive, send)
    assert (dict(sent[0]['headers']).get(b'connection') == b'close') == close
    assert sent[1]['body'] == b'{}'
