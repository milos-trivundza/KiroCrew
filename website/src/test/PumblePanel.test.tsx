import { fireEvent, render, screen, waitFor } from '@testing-library/react'
import { QueryClient, QueryClientProvider } from '@tanstack/react-query'
import { MemoryRouter } from 'react-router-dom'
import { PumblePanel } from '../pages/settings/PumblePanel'
import { PumbleLogo } from '../components/PumbleLogo'

const mocks = vi.hoisted(() => ({
  getConfig: vi.fn(),
  saveConfig: vi.fn(),
}))

vi.mock('../api/client', () => ({
  api: {
    getPumbleConfig: mocks.getConfig,
    savePumbleConfig: mocks.saveConfig,
  },
}))

const USER_ID = '66a1b2c3d4e5f60718293a4b'
const APP_ID_LABEL = 'App ID (required)'
const SAVE = 'Save Pumble settings'

/** Config as GET /api/pumble/config returns it; both secrets stored. */
function config(overrides: Record<string, unknown> = {}) {
  return {
    connected: false,
    connect_error: '',
    configured: true,
    read_only: false,
    bot_token_set: true,
    bot_token_preview: 'tok…9f2a',
    bot_id_set: true,
    bot_id_preview: 'key…77b1',
    enabled: true,
    allowed_user_ids: [USER_ID],
    app_id: 'app-1234',
    soft_threshold_pct: 80,
    hard_threshold_pct: 95,
    ...overrides,
  }
}

function renderPanel() {
  const queryClient = new QueryClient({ defaultOptions: { queries: { retry: false } } })
  return render(
    <MemoryRouter>
      <QueryClientProvider client={queryClient}>
        <PumblePanel />
      </QueryClientProvider>
    </MemoryRouter>,
  )
}

describe('PumblePanel', () => {
  beforeEach(() => {
    vi.clearAllMocks()
    mocks.getConfig.mockResolvedValue(config())
    mocks.saveConfig.mockResolvedValue({ ok: true, restart_required: true, verify_warning: '' })
  })

  it('renders the name, logo and the three credential/identifier fields', async () => {
    const { container } = renderPanel()
    expect(await screen.findByRole('heading', { name: 'Pumble' })).toBeInTheDocument()
    // The header logo is decorative: an img with an empty alt, hidden from AT.
    const logo = container.querySelector('img[aria-hidden="true"]')
    expect(logo).not.toBeNull()
    expect(logo).toHaveAttribute('width', '20')
    expect(screen.getByLabelText(APP_ID_LABEL)).toBeInTheDocument()
    // The setup guide names the same values in mono spans; match the field labels only.
    expect(screen.getByText('Pumble bot token')).toBeInTheDocument()
    expect(screen.getByText('App key', { ignore: 'script, style, .font-mono' })).toBeInTheDocument()
    // Stored secrets render only as masked previews.
    expect(screen.getByText(/tok…9f2a/)).toBeInTheDocument()
    expect(screen.getByText(/key…77b1/)).toBeInTheDocument()
  })

  it('seeds the app id input from getPumbleConfig by its own key', async () => {
    renderPanel()
    expect(await screen.findByLabelText(APP_ID_LABEL)).toHaveValue('app-1234')
  })

  it('seeds a blank app id when the response omits the field', async () => {
    const { app_id: _omitted, ...rest } = config()
    mocks.getConfig.mockResolvedValue(rest)
    renderPanel()
    expect(await screen.findByLabelText(APP_ID_LABEL)).toHaveValue('')
  })

  it('marks the app id as required and passes its configKey through', async () => {
    renderPanel()
    const input = await screen.findByLabelText(APP_ID_LABEL)
    expect(input).toHaveAttribute('placeholder', 'Paste the App ID')
    const row = document.querySelector('[data-setting-key="pumble.app_id"]')
    expect(row).not.toBeNull()
    expect(row).toHaveAttribute('data-setting-label', APP_ID_LABEL)
  })

  it('names the missing app id when creds and allow-list are set but it is blank', async () => {
    mocks.getConfig.mockResolvedValue(config({ configured: false, app_id: '  ' }))
    renderPanel()
    expect(
      await screen.findByText(
        'App ID is not set, so the Pumble channel cannot start. Fill it in below and restart the gateway.',
      ),
    ).toBeInTheDocument()
  })

  it('shows no required-identifier hint once the app id is set', async () => {
    mocks.getConfig.mockResolvedValue(config({ configured: false }))
    renderPanel()
    await screen.findByLabelText(APP_ID_LABEL)
    expect(screen.queryByText(/is not set, so the Pumble channel cannot start/)).not.toBeInTheDocument()
  })

  it('prefers the empty-allow-list hint over the identifier hint', async () => {
    mocks.getConfig.mockResolvedValue(config({ configured: false, app_id: '', allowed_user_ids: [] }))
    renderPanel()
    expect(await screen.findByText(/No user IDs allowed yet, so the bot ignores every message/)).toBeInTheDocument()
    expect(screen.queryByText(/is not set, so the Pumble channel cannot start/)).not.toBeInTheDocument()
  })

  it('saves the app id trimmed alongside both secrets and the allow-list', async () => {
    renderPanel()
    fireEvent.change(await screen.findByLabelText(APP_ID_LABEL), { target: { value: '  app-9999  ' } })

    const replaceButtons = screen.getAllByRole('button', { name: 'Replace' })
    expect(replaceButtons).toHaveLength(2)
    replaceButtons.forEach(btn => fireEvent.click(btn))
    fireEvent.change(screen.getByPlaceholderText('Paste the bot token'), { target: { value: ' new-token ' } })
    fireEvent.change(screen.getByPlaceholderText('Paste the App key'), { target: { value: 'new-app-key' } })

    fireEvent.change(screen.getByPlaceholderText('user-id'), { target: { value: 'second-user' } })
    fireEvent.click(screen.getByRole('button', { name: 'Add' }))
    fireEvent.click(screen.getByRole('button', { name: SAVE }))

    await waitFor(() => expect(mocks.saveConfig).toHaveBeenCalledTimes(1))
    expect(mocks.saveConfig).toHaveBeenCalledWith(expect.objectContaining({
      app_id: 'app-9999',
      bot_token: 'new-token',
      bot_id: 'new-app-key',
      allowed_user_ids: [USER_ID, 'second-user'],
    }))
  })

  it('sends a cleared app id as an empty string rather than omitting it', async () => {
    renderPanel()
    fireEvent.change(await screen.findByLabelText(APP_ID_LABEL), { target: { value: '' } })
    fireEvent.click(screen.getByRole('button', { name: SAVE }))

    await waitFor(() => expect(mocks.saveConfig).toHaveBeenCalledTimes(1))
    const payload = mocks.saveConfig.mock.calls[0][0]
    expect(payload).toHaveProperty('app_id', '')
    // Untouched secrets are not resent.
    expect(payload).not.toHaveProperty('bot_token')
    expect(payload).not.toHaveProperty('bot_id')
  })

  it('rejects an allow-list id containing whitespace', async () => {
    renderPanel()
    fireEvent.change(await screen.findByPlaceholderText('user-id'), { target: { value: 'bad id' } })
    fireEvent.click(screen.getByRole('button', { name: 'Add' }))
    fireEvent.click(screen.getByRole('button', { name: SAVE }))

    await waitFor(() => expect(mocks.saveConfig).toHaveBeenCalledTimes(1))
    expect(mocks.saveConfig.mock.calls[0][0].allowed_user_ids).toEqual([USER_ID])
  })

  it('disables the inputs when the config is read-only', async () => {
    mocks.getConfig.mockResolvedValue(config({ read_only: true }))
    renderPanel()
    expect(await screen.findByLabelText(APP_ID_LABEL)).toBeDisabled()
    expect(screen.getByText(/Pumble settings are managed on the machine running/)).toBeInTheDocument()
    expect(screen.getByRole('switch', { name: 'Enable Pumble' })).toHaveAttribute('aria-disabled', 'true')
    expect(screen.queryByRole('button', { name: 'Replace' })).not.toBeInTheDocument()
  })
})

describe('PumbleLogo', () => {
  it('renders a decorative img at the default size', () => {
    const { container } = render(<PumbleLogo />)
    const img = container.querySelector('img')!
    expect(img).toHaveAttribute('alt', '')
    expect(img).toHaveAttribute('aria-hidden', 'true')
    expect(img).toHaveAttribute('width', '16')
    expect(img).toHaveAttribute('height', '16')
    expect(img.getAttribute('src')).toBeTruthy()
  })

  it('honours an explicit size', () => {
    const { container } = render(<PumbleLogo size={32} />)
    expect(container.querySelector('img')).toHaveAttribute('width', '32')
  })
})
