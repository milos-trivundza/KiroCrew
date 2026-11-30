import { Trans } from 'react-i18next'
import { PumbleLogo } from '../../components/PumbleLogo'
import { api } from '../../api/client'
import { i18nT } from '../../i18n/t'
import { BotChannelPanel, type BotChannelSpec } from './BotChannelPanel'

const SETUP_GUIDE = 'https://github.com/kirodotdev/KiroCrew/blob/main/src/kiro_crew/docs/pumble-integration.md'

/**
 * The Pumble channel spec, built PER RENDER.
 *
 * Module scope would freeze the boot language for the life of the tab: an
 * `i18nT()` call in a module-level object resolves once at import, before the
 * user has picked a language, and never re-resolves on a switch
 * (`src/i18n/moduleLevel.test.ts` fails the build on exactly that). Building it
 * in a function moves every lookup into render, which is safe because
 * `BotChannelPanel` reads the spec during render only.
 *
 * Pumble has THREE credentials (an access token, an app key, an app id). The
 * shared panel exposes two secret
 * slots, so the two real secrets map onto them — the PRIMARY slot carries the
 * access token, the SECOND the app key. The app id is
 * NOT a secret (it is a path segment in the handshake URL), so it is
 * declared as an `identifier` and rendered in the clear: masking it would make
 * it unverifiable without making it secret. app_id is marked required
 * because the channel cannot start without it.
 */
function pumbleSpec(): BotChannelSpec {
  return {
    // Product name — not translated.
    name: 'Pumble',
    // The session-key namespace, which the panel's per-channel controls key on.
    namespace: 'pumble',
    queryKey: 'pumble-config',
    logo: <PumbleLogo size={20} />,
    description: i18nT('pages.settings.pumblePanel.description'),
    // The app opens the outbound WebSocket to this host; named so the
    // failed-to-start hint can point at egress rather than at the credentials.
    host: 'api-ga.pumble.com',
    setupGuide: SETUP_GUIDE,
    guideTitle: i18nT('pages.settings.channels.get_your_bot_credentials'),
    guideBody: (
      <Trans
        i18nKey="pages.settings.pumblePanel.guide_body"
        components={{ mono: <span className="font-mono" /> }}
      />
    ),
    guideLink: {
      label: i18nT('pages.settings.pumblePanel.open_workspace'),
      href: 'https://pumble.com',
    },
    // Second secret slot = PUMBLE_APP_KEY (the x-app-token header).
    secondCredential: {
      label: i18nT('pages.settings.pumblePanel.app_key_label'),
      description: i18nT('pages.settings.pumblePanel.app_key_description'),
      placeholder: i18nT('pages.settings.pumblePanel.app_key_placeholder'),
    },
    // Primary secret slot = PUMBLE_ACCESS_TOKEN.
    tokenLabel: i18nT('pages.settings.pumblePanel.token_label'),
    tokenDescription: i18nT('pages.settings.pumblePanel.token_description'),
    tokenPlaceholder: i18nT('pages.settings.pumblePanel.token_placeholder'),
    allowlistDescription: i18nT('pages.settings.pumblePanel.allowlist_description'),
    allowlistPlaceholder: 'user-id',
    // Pumble user ids are opaque: non-empty, whitespace-free, matching the
    // backend's shape-only check. No fixed prefix to assert.
    allowlistValidate: v => v.length > 0 && v.length <= 128 && !/\s/.test(v),
    // The bare `/compact` and `/new` are DEPRECATED aliases that `/kiro help`
    // deliberately leaves unlisted so they do not spread, so naming them here
    // would advertise the one spelling the channel is trying to retire.
    thresholdDescription: i18nT('pages.settings.channels.threshold_description', {
      compact: '/kiro compact',
      new: '/kiro new',
    }),
    emptyAllowlistHint: i18nT('pages.settings.pumblePanel.empty_allowlist_hint'),
    // Non-secret settings, so the whole channel is configurable from the panel.
    // app_id is REQUIRED: it is part of the handshake URL path, so the channel
    // cannot start without it however complete the two secrets are.
    //
    // The bot's own user id is deliberately NOT a field anywhere -- not in this
    // panel and not in config.json. The backend reads it from the access token's
    // `workspaceUser` claim, so asking the operator to paste an id derivable from
    // the credential they just pasted would be busywork with a typo mode.
    identifiers: [
      {
        key: 'app_id',
        label: i18nT('pages.settings.pumblePanel.app_id_label'),
        description: i18nT('pages.settings.pumblePanel.app_id_description'),
        placeholder: i18nT('pages.settings.pumblePanel.app_id_placeholder'),
        required: true,
        configKey: 'pumble.app_id',
      },
      // No api_base field: the API endpoint is fixed in pumble/client.py, with
      // PUMBLE_API_URL (the same env var the vendor's SDK reads) as the only
      // escape hatch for a self-hosted backend. An operator has exactly one
      // Pumble to talk to, so a per-install endpoint was a field everyone had to
      // read past and nobody needed to set.
    ],
    getConfig: api.getPumbleConfig,
    saveConfig: api.savePumbleConfig,
    // The badge tracks the handshake, which a revoked credential fails within
    // seconds of a restart; refresh so that correction reaches the UI.
    refetchInterval: 15_000,
  }
}

/** Pumble channel-integration settings. */
export function PumblePanel() {
  return <BotChannelPanel spec={pumbleSpec()} />
}
