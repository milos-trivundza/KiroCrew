# Pumble Integration

Talk to your Kiro Crew agent from Pumble, through a Pumble app bot. Register the
app, drop in three values, and you're chatting in a direct message.

Like Telegram, WeCom, and Feishu, the connection is outbound-only: Kiro Crew opens
a WebSocket to Pumble, so there's no callback URL, public hostname, or open port to
manage.

## Setup

You need:

- A running Kiro Crew gateway (`kirocrew gateway`), with the dashboard open on the
  same machine — credential edits are accepted from the local machine only.
- Permission to add apps in your Pumble workspace (a workspace owner or admin).

Setup takes about ten minutes: create the app from the manifest below, install
it, hand Kiro Crew three values, and allow-list yourself.

### 1. Create the app from the Kiro Crew manifest

The manifest below declares everything the channel needs: the bot, socket mode,
the scopes, the message event, the `/kiro` command and button handling. Pasting it
saves you configuring each of those by hand, and a missing one usually fails
silently.

1. In Pumble, click the **three dots next to the workspace name**, hover
   **Workspace settings**, and select **Configure apps**.
2. Click **+ Create app**, then **Create from manifest**.
3. Replace the editor's contents with this manifest and create the app:

```json
{
  "name": "kiro-crew",
  "displayName": "Kiro Crew",
  "bot": true,
  "botTitle": "Kiro Crew",
  "socketMode": true,
  "scopes": {
    "botScopes": [
      "messages:read",
      "messages:write",
      "messages:edit",
      "messages:delete",
      "reaction:write",
      "channels:read",
      "channels:write"
    ],
    "userScopes": []
  },
  "eventSubscriptions": {
    "events": ["NEW_MESSAGE"]
  },
  "slashCommands": [
    {
      "command": "/kiro",
      "url": "https://localhost/kiro",
      "description": "Talk to Kiro Crew: /kiro help lists the commands",
      "usageHint": "help | new | stop | compact | agent"
    }
  ],
  "blockInteraction": {
    "url": "https://localhost/kiro"
  },
  "shortcuts": [],
  "dynamicMenus": []
}
```

Change `displayName` and `botTitle` if you want the bot to appear under another
name. `name` is the app's internal id: lowercase, no spaces, at most 32
characters.

The `url` values are placeholders and are never called. In socket mode, events,
commands and button presses all arrive over the WebSocket Kiro Crew opens. Pumble
still requires each entry to name a URL, and the entry itself has to be there,
because that is what routes the traffic to the app.

When the app is created, Pumble shows its credentials. Copy the **App ID** and the
**App key**. You don't need the client secret or the signing secret.

### 2. Install the app and copy the bot token

Click **Install app** and approve the scopes. Once it is installed, copy the
**bot token**. You now have the three values Kiro Crew needs:

| Value | Where it goes | Secret? |
| --- | --- | --- |
| **App ID** | `PUMBLE_APP_ID`, a path segment in the connection URL | No |
| **App key** | `PUMBLE_APP_KEY`, sent as the `x-app-token` header | Yes |
| **Bot token** | `PUMBLE_ACCESS_TOKEN`, sent as the `token` header | Yes |

Use the **bot** token, not the user token. Kiro Crew reads the bot's own Pumble
user id out of this token, and uses it to ignore the bot's own messages and to
recognise @mentions. With the user token in its place, the id it reads is yours,
so it can mistake your messages for its own and never answer them.

The bot token is an RSA-signed JWT and is **long**. Over a thousand characters is
normal, and it grows with every scope you grant, so copy the whole thing.

### 3. Give Kiro Crew the credentials

In the dashboard, open **Settings → Messaging Channels → Pumble** and fill in:

- **App ID** — the app ID.
- **App key** — the app key.
- **Pumble bot token** — the bot token.

Then switch on **Enable Pumble** and click save. The two secrets are stored in Kiro Crew's
secrets vault, with `~/.kiro/crew/.env` holding only `secret://` references to
them; the app ID is stored as given.

Prefer files? Write them yourself instead:

```
# ~/.kiro/crew/.env  (owner-only, 0600)
PUMBLE_APP_ID=your-app-id
PUMBLE_APP_KEY=your-app-key
PUMBLE_ACCESS_TOKEN=your-bot-token
```

`PUMBLE_APP_KEY` and `PUMBLE_ACCESS_TOKEN` are read from there and the environment
only, never from `config.json`, so the two real secrets stay out of any file the
agent can read. `PUMBLE_APP_ID` may sit in `config.json` instead if you prefer.

Restart the gateway after the credentials change: they are read when it starts.

### 4. Allow-list yourself

The allow-list starts **empty, and empty means nobody** — an installed app is
reachable by everyone in the workspace, so the bot answers only the Pumble user
ids you list. You need your own Pumble user id. In Pumble, open your notes-to-self
conversation (the DM with yourself), open its details and choose **Copy user ID**.

If you can't find it, let the bot tell you instead:

1. Open a direct message with the bot and send it anything. It will not answer
   yet.
2. On the gateway machine, run:

   ```bash
   kirocrew security events --since 10m -n 200 | grep pumble_transport.authorize
   ```

   The bot refused the message and recorded it as a
   `pumble_transport.authorize → denied` event. The id after `caller:` is your
   Pumble user id.
3. Add that id under **Allowed user IDs** in the Pumble settings panel and save, or
   in `~/.kiro/crew/config.json`:

   ```json
   "pumble": {
     "enabled": true,
     "allowed_user_ids": ["your-pumble-user-id"]
   }
   ```

The allow-list applies straight away; no restart needed.

### 5. Say hi

DM the bot again. You should see 👀 on your message, a "Kiro is thinking…" line
only you can see, and then the answer with a ✅. Try `/kiro help` for the commands.

The settings panel's badge shows **Connected** once the WebSocket handshake has
succeeded. If it stays red, its hint says why; otherwise see
[Troubleshooting](#troubleshooting).

## How the connection works

The transport is an **outbound WebSocket** — no public webhook is needed.

- **Handshake.** `GET {api_base}/apps/{appId}/websocket-connection?appKey={appKey}`
  returns a per-connection `wss` URL, and a reconnect re-runs the handshake.
- **Auth headers.** `token: <accessToken>` plus `x-app-token: <appKey>` — **not**
  an `Authorization: Bearer` header.
- **Keepalive.** A literal `"ping"` TEXT frame every 25 seconds, answered by the
  server with `"pong"`.

## Access control

Deny-by-default:

- **`allowed_user_ids` is the allow-list.** An empty list authorises **nobody**.
- **Being allow-listed is not the same as being addressed.** Who *may* drive a
  turn and *where* the bot answers are separate questions — see
  [Where the bot answers](#where-the-bot-answers).
- **Outbound is never broader than inbound** — the bot only ever replies where an
  allow-listed owner has already written.
- **Every denial is audited.** Rejected inbound messages write a SEL audit record,
  so an unexpected sender shows up in `kirocrew security posture` rather than
  vanishing.

## Where the bot answers

Access is granted per **user**, and that grant is what routes events: Pumble sends
the app a message event when one of the users who authorized it is among the recipients.

| Conversation | Rule |
| --- | --- |
| **Direct message with the bot** | Answers everything (`always`). |
| **Public channel** | Answers when @mentioned (`mention`). It need not be a member. |
| **Private channel it is in** | Answers when @mentioned (`mention`). |
| **Anything it cannot see** — someone else's DM, your notes-to-self, a private channel it is not in | **Never answers**, whether or not you @mention it. |

The visibility rule is not configurable, and refusals are recorded as
security-audit events, so "the bot ignored me" can be told apart from "the bot
never received it" — inspect them with `kirocrew security events`.

The bot answers in a thread under your message, and each thread is its own
conversation: start a new message for a new topic. In a channel, replies in a thread
the bot has answered need no @mention.

Approval prompts offer **Approve**, **Deny** and **Trust session**, which
auto-approves the rest of that thread until the gateway restarts.

Each thread is also a dashboard session. Messages sent there reach a DM thread, but
not a channel thread.

Three modes are supported — `always` (answer everything), `mention` (answer only
when the bot is @mentioned), and `off` (ignore, even a mention).

To change the mode for one conversation, add it to the `pumble` section of
`~/.kiro/crew/config.json`, keyed by the conversation's id. There is no dashboard
control for this.

```json
"pumble": {
  "dm_activation": "always",
  "channel_activation": {
    "<team-channel-id>": "always",
    "<noisy-channel-id>": "off"
  }
}
```

- **The conversation id:** in Pumble, open the conversation's details and choose
  **Copy channel ID**. It is the id of that channel or DM, not of a user.
- **`dm_activation`** sets the mode for every direct message with the bot, and
  `channel_activation` overrides it per conversation, so you can also silence one
  specific DM.
- **It applies straight away:** the gateway reads these on the next message, so
  there is nothing to restart. You can also set them from the command line:
  `kirocrew config set pumble.dm_activation mention`.

An override sets the *mode* only. It cannot make the bot answer in a conversation
it cannot see.

Two things are exempt from the activation *mode*. A **`/kiro …` command** always
runs, because typing it is explicit addressing. An **open approval prompt** can
always be answered, because it belongs to a turn you already started rather than
being a new one. Neither is exempt from the visibility rule: a `/kiro new` or an
`ok` typed into a conversation the bot cannot see is not addressed to it, and an
approval is answered only from the conversation whose turn raised it. Pressing an
option button the bot offered also counts as addressing it, so it works in a
`mention` channel — but not in one set to `off`.

### One session per conversation

Each conversation gets its own session. A DM with the bot is keyed on you; every
channel is keyed on the channel. So nothing said in your DM becomes context for a
reply in a channel, and a message in one channel never folds into a turn running
in another. An unattended notice (a cron result, a finished subagent) is never
posted into a channel: a channel's audience is a room rather than you, so only a
DM session's notices reach Pumble.

## Commands

Commands are **one registered slash-command namespace**: `/kiro <subcommand>`.

| Subcommand | Effect |
| --- | --- |
| `/kiro help` | Show the available subcommands. |
| `/kiro new` | Start a fresh session; the old context is dropped. |
| `/kiro compact` | Compact the current context in place. |
| `/kiro stop` | Stop the current reply. |
| `/kiro agent` / `/kiro agent <name>` | Show the agent this conversation runs / switch it. |
| `/kiro ping` | Liveness check. |
| `/kiro spawn` / `/kiro spawn list` | Spawn a subagent / list running subagents. |
| `/kiro task run\|status\|cancel` | Drive the task runner. |
| `/kiro cron list\|remove\|pause\|resume\|remove all` | Manage scheduled jobs. |
| `/kiro yolo` | Auto-approve tools for a while. |

### Why the namespace exists

You must register a **single** slash command `/kiro` in your Pumble app manifest.
Until you do, `/kiro …` does not reach the agent as a command. Do not count on it
arriving as ordinary text either: Pumble routes a registered command as a
structurally different `SLASH_COMMAND` frame carrying a correlation id it waits on,
and an unregistered one is the client's business rather than the app's.

## Troubleshooting

If you created the app from the manifest above, its scopes and entries are already
right, so what is left is mostly credentials and where the bot is allowed to answer:

| Symptom | Cause |
| --- | --- |
| A channel @mention is ignored, and the log warns the bot user id could not be resolved | The access token carried no `workspaceUser` claim, which is the only place the bot's own id comes from. Mention matching needs that id, so a mention-gated conversation refuses everything until it resolves — reinstall the app and paste the new bot token. |
| The bot ignores a DM between you and a colleague, even when you @mention it | Working as designed. It is not a member of that conversation, so it never answers there. The refusal is in the SEL audit as `conversation is not visible to the bot`. |
| The bot ignores a channel message even though you are allow-listed | Working as designed: a shared channel defaults to `mention`. @mention the bot, or set that conversation to `always` in `pumble.channel_activation`. The refusal is in the SEL audit as `activation=mention, bot not addressed`. |
| The bot answers every message in a shared channel | That conversation is set to `always` in `pumble.channel_activation`. |
| Badge stays red with both secrets filled in | `allowed_user_ids` is empty — deny-by-default authorises nobody — or `app_id` is blank. The panel's hint says which. |
| Badge is red with "Pumble refused the bot's API calls" | The WebSocket connects, but Pumble refuses the bot's REST calls, so the bot cannot tell a DM from a shared channel and ignores your messages. The bot token is not from the Pumble workspace the gateway connects to, or was revoked. Reinstall the app, paste the new bot token, and restart. |
| Credentials rejected at the handshake | The two secrets are swapped. The panel's **primary** secret slot is the **access token**; the second is the **app key**. |
| Badge shows **Connected**, but the bot never answers you and nothing is refused in the audit | Most likely the **user** token was pasted instead of the **bot** token, so the bot takes your messages for its own and skips them. Paste the bot token and restart. |

## Settings reference

| Key | Default | What it does |
| --- | --- | --- |
| `pumble.enabled` | `false` | Top-level switch. Also needs the env credentials. |
| `pumble.allowed_user_ids` | `[]` | Who may DM the bot. Empty = nobody. |
| `pumble.dm_activation` | `"always"` | How a direct conversation is handled: `always`, `mention` or `off`. |
| `pumble.channel_activation` | `{}` | Per-conversation override, keyed by conversation id. Unlisted shared channels default to `mention`. |
| `pumble.soft_threshold_pct` | `80` | Nudge to `/kiro compact` or `/kiro new` past this much context. |
| `pumble.hard_threshold_pct` | `95` | Compact automatically past this much context. |
| `pumble.session_folder` | `""` | Sidebar folder these sessions are filed into. Empty = off. |

Credentials: `PUMBLE_APP_KEY` and `PUMBLE_ACCESS_TOKEN` are read from the
environment only. `PUMBLE_APP_ID` may come from `config.json` or the environment.

Every `pumble.*` setting applies to the running gateway without a restart:
`enabled` and `app_id` reconnect the channel, and the rest take effect on the
next message — a user removed from `allowed_user_ids` is refused from then on.
Only the credentials need a restart, because the gateway reads `.env` once, when
it starts.

## How it fits together

The channel is a thin transport over the shared messaging core — the same
`TurnDriver` (credential redaction, tool-approval ladder, SEL audit) every other
channel uses.

| File | Role |
| --- | --- |
| `pumble/client.py` | Outbound-WebSocket handshake, `"ping"`/`"pong"` keepalive, REST reply, and the bot's own id from the token's `workspaceUser` claim |
| `pumble/transport.py` | Authorisation (deny-by-default) and normalisation |
| `pumble/transport_dispatch.py` | Drives `TurnDriver`, owns the `/kiro` command surface and the activation gate |
| `pumble/renderer.py` | Buffers the turn, sends one reply; drives the "thinking" indicator |
| `pumble/commands.py` | The `/kiro` namespace parser, its subcommand table, and the help text |
| `pumble/gateway.py` | `maybe_start_pumble()` boot entry point |

## Related docs

- [Channel capabilities](channel-capabilities.md): the channel matrix — streaming, buttons, uploads, reply length, approval timeout
- [Feishu Integration](feishu-integration.md)
- [Webex Integration](webex-integration.md)
- [Getting Started](getting-started.md): install, first run, connecting a channel
- [Configuration](configuration.md): the config file and environment variables
