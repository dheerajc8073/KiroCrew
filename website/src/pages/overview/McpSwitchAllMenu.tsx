import { ChevronDown, ToggleLeft, ToggleRight } from 'lucide-react'
import { Btn } from '../../components/ui'
import { DropdownMenu, DropdownMenuContent, DropdownMenuItem, DropdownMenuTrigger } from '../../components/ui/dropdown-menu'
import { i18nT } from '../../i18n/t'

/**
 * The MCP Servers toolbar's bulk switch: All on and All off in one menu, so the
 * toolbar keeps two controls (this and Probe MCP servers). An item is offered
 * only with a handler, i.e. when it would stage something; the trigger is
 * disabled while Apply runs or when neither would.
 */
export default function McpSwitchAllMenu({ disabled, onAllOn, onAllOff }: {
  disabled: boolean
  onAllOn?: () => void
  onAllOff?: () => void
}) {
  return (
    <DropdownMenu>
      <DropdownMenuTrigger asChild disabled={disabled || (!onAllOn && !onAllOff)}>
        <Btn data-testid="mcp-switch-all">
          <ToggleRight size={14} /> {i18nT('pages.overview.mcpTab.switch_all')} <ChevronDown size={12} />
        </Btn>
      </DropdownMenuTrigger>
      <DropdownMenuContent align="end">
        <DropdownMenuItem disabled={!onAllOn} onSelect={onAllOn} title={i18nT('pages.overview.mcpTab.all_on_help')} data-testid="mcp-all-on">
          <ToggleRight size={13} className="shrink-0" />
          <span>{i18nT('pages.overview.mcpTab.all_on')}</span>
        </DropdownMenuItem>
        <DropdownMenuItem disabled={!onAllOff} onSelect={onAllOff} title={i18nT('pages.overview.mcpTab.all_off_help')} data-testid="mcp-all-off">
          <ToggleLeft size={13} className="shrink-0" />
          <span>{i18nT('pages.overview.mcpTab.all_off')}</span>
        </DropdownMenuItem>
      </DropdownMenuContent>
    </DropdownMenu>
  )
}
