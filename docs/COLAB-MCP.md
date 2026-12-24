# Google Colab через MCP

Два официальных сервера Google. Они независимы: можно подключить один или оба.

| | Удалённый (коннектор claude.ai) | Локальный (`.mcp.json`) |
|---|---|---|
| Где работает | claude.ai, приложения Claude, облачные сессии Claude Code | Claude Code на компьютере с браузером |
| Что делает | Создаёт среду Colab (CPU, GPU, TPU) и выполняет в ней Python | Управляет ноутбуком в открытой вкладке Colab |
| Настройка | Один раз: свой OAuth-клиент Google | Только `uv`; одобрить сервер при первом запуске |
| Источник | `https://colaboratory.googleapis.com/mcp` | [`googlecolab/colab-mcp`](https://github.com/googlecolab/colab-mcp) |

> ⚠️ Пакет `colab-mcp` **на PyPI — чужой проект**, не Google. Не запускайте `uvx colab-mcp`: в `.mcp.json` указан
> репозиторий Google с зафиксированным коммитом.

## Удалённый сервер

Google не поддерживает автоматическую регистрацию клиентов, поэтому OAuth-клиент создаёт владелец аккаунта.

1. В [Google Cloud Console](https://console.cloud.google.com/) выберите или создайте проект и включите API
   [`colaboratory.googleapis.com`](https://console.cloud.google.com/apis/library/colaboratory.googleapis.com).
2. Настройте [экран согласия OAuth](https://console.cloud.google.com/auth/overview): тип External, себя добавьте в
   Test users, область доступа — `https://www.googleapis.com/auth/colaboratory`.
3. Создайте [OAuth-клиент](https://console.cloud.google.com/auth/clients) типа **Web application** с адресом
   возврата `https://claude.ai/api/mcp/auth_callback`.
4. На странице [коннекторов Claude](https://claude.ai/customize/connectors) добавьте свой коннектор: имя
   `Google Colab`, адрес `https://colaboratory.googleapis.com/mcp`, Client ID и Client Secret — в расширенных
   настройках. Нажмите Connect и войдите в Google.
5. Проверка: попросите Claude вызвать `get_subscription`, затем `list_runtime_specs`.

Client Secret не присылайте в чат и не коммитьте. Пока приложение в статусе Testing, Google может требовать
повторный вход раз в 7 дней.

## Локальный сервер

1. Установите [`uv`](https://github.com/astral-sh/uv), запустите `claude` в корне репозитория и одобрите сервер `colab`.
2. Попросите: «подключись к Colab». Откроется вкладка Colab; подтвердите подключение в течение 60 секунд.
3. После этого появятся инструменты ноутбука.

В облачной сессии браузера нет, поэтому там `open_colab_browser_connection` через 60 секунд вернёт `false`.
Это ожидаемо: используйте удалённый сервер. `timeout` в `.mcp.json` — 10 минут на вызов: 30 секунд из README Google
меньше, чем сервер ждёт подключения вкладки.

## Приватность

Colab — внешний сервис. `data/private/`, чаты и любые данные пользователей туда не загружаются; только публичные и
синтетические данные.
