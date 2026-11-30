import pumbleLogoUrl from '../assets/pumble-logo.svg'

/**
 * Pumble channel brand mark. Importing the asset lets Vite emit a hashed URL
 * under /assets, which the production gateway serves (same treatment as
 * feishu-logo.svg — see vite.config.ts).
 *
 * The bundled SVG is Pumble's own artwork, used unmodified; see the provenance
 * comment in `src/assets/pumble-logo.svg`. Every call site — the channel list,
 * the panel header, `ChannelBrandIcon` — renders it through this component, so
 * that one file is the only place to touch if the mark changes.
 */
export function PumbleLogo({ size = 16 }: { size?: number }) {
  return <img src={pumbleLogoUrl} width={size} height={size} alt="" aria-hidden="true" />
}
