import { describe, expect, it, vi } from 'vitest'
import { Agent } from '../agent.js'
import { McpClient } from '../../mcp.js'
import { McpTool } from '../../tools/mcp-tool.js'
import { MockMessageModel } from '../../__fixtures__/mock-message-model.js'
import { collectGenerator } from '../../__fixtures__/model-test-helpers.js'
import { createMockTool } from '../../__fixtures__/tool-helpers.js'
import { BeforeInvocationEvent } from '../../hooks/events.js'
import { SlidingWindowConversationManager } from '../../conversation-manager/sliding-window-conversation-manager.js'
import { Message } from '../../types/messages.js'
import type { Plugin } from '../../plugins/plugin.js'
import { SessionManager } from '../../session/session-manager.js'

class StatefulMockModel extends MockMessageModel {
  override get stateful(): boolean {
    return true
  }
}

describe('Agent.clone()', () => {
  describe('basic propagation', () => {
    it('returns a new Agent instance', () => {
      const template = new Agent({ model: new MockMessageModel(), printer: false })
      const clone = template.clone()
      expect(clone).toBeInstanceOf(Agent)
      expect(clone).not.toBe(template)
    })

    it('shares the same model reference', () => {
      const model = new MockMessageModel()
      const template = new Agent({ model, printer: false })
      const clone = template.clone()
      expect(clone.model).toBe(model)
    })

    it('shares system prompt, name, description, id', () => {
      const template = new Agent({
        model: new MockMessageModel(),
        printer: false,
        systemPrompt: 'You are a helper',
        name: 'helper-agent',
        description: 'a helper',
        id: 'tpl-1',
      })
      const clone = template.clone()
      expect(clone.systemPrompt).toBe('You are a helper')
      expect(clone.name).toBe('helper-agent')
      expect(clone.description).toBe('a helper')
      expect(clone.id).toBe('tpl-1')
    })
  })

  describe('messages independence', () => {
    it('starts with empty messages by default', () => {
      const template = new Agent({
        model: new MockMessageModel(),
        printer: false,
        messages: [{ role: 'user', content: [{ text: 'seeded' }] }],
      })
      const clone = template.clone()
      expect(clone.messages).toEqual([])
    })

    it('mutating the clone messages does not affect the template', async () => {
      const template = new Agent({
        model: new MockMessageModel().addTurn({ type: 'textBlock', text: 'ok' }),
        printer: false,
      })
      const clone = template.clone()
      // Streaming on the clone mutates clone.messages — must not touch template.
      await collectGenerator(clone.stream('hello'))
      expect(clone.messages.length).toBeGreaterThan(0)
      expect(template.messages).toEqual([])
    })

    it('honours messages override', () => {
      const seed = [Message.fromMessageData({ role: 'user', content: [{ text: 'history' }] })]
      const template = new Agent({ model: new MockMessageModel(), printer: false })
      const clone = template.clone({ overrides: { messages: seed } })
      expect(clone.messages.length).toBe(1)
    })
  })

  describe('state independence', () => {
    it('starts with fresh appState/modelState', () => {
      const template = new Agent({
        model: new MockMessageModel(),
        printer: false,
        appState: { counter: 1 },
      })
      template.appState.set('counter', 99)
      const clone = template.clone()
      // Defaults to *constructor-time* state, not live state.
      expect(clone.appState.get('counter')).toBe(1)
      // The template's live mutation does not persist on the clone.
      clone.appState.set('counter', 7)
      expect(template.appState.get('counter')).toBe(99)
    })

    it('copyState: true copies the template current state', () => {
      const template = new Agent({
        model: new MockMessageModel(),
        printer: false,
      })
      template.appState.set('a', 1)
      template.modelState.set('responseId', 'resp_42')
      const clone = template.clone({ copyState: true })
      expect(clone.appState.get('a')).toBe(1)
      expect(clone.modelState.get('responseId')).toBe('resp_42')
      // Independent stores afterwards
      template.appState.set('a', 999)
      expect(clone.appState.get('a')).toBe(1)
    })

    it('throws when copyState collides with explicit appState/modelState override', () => {
      const template = new Agent({ model: new MockMessageModel(), printer: false })
      expect(() => template.clone({ copyState: true, overrides: { appState: { x: 1 } } })).toThrow(/copyState/)
    })

    it('overrides.appState wins when copyState is not set', () => {
      const template = new Agent({
        model: new MockMessageModel(),
        printer: false,
        appState: { x: 1 },
      })
      const clone = template.clone({ overrides: { appState: { y: 2 } } })
      expect(clone.appState.get('x')).toBeUndefined()
      expect(clone.appState.get('y')).toBe(2)
    })
  })

  describe('id override', () => {
    it('id override flows through', () => {
      const template = new Agent({ model: new MockMessageModel(), printer: false, id: 'tpl' })
      const clone = template.clone({ overrides: { id: 'thread-1' } })
      expect(clone.id).toBe('thread-1')
    })

    it('without override, clone inherits the template id', () => {
      const template = new Agent({ model: new MockMessageModel(), printer: false, id: 'tpl' })
      const clone = template.clone()
      expect(clone.id).toBe('tpl')
    })
  })

  describe('tools', () => {
    it('function tools propagate', () => {
      const fnTool = createMockTool('greet', () => 'hi')
      const template = new Agent({ model: new MockMessageModel(), tools: [fnTool], printer: false })
      const clone = template.clone()
      expect(clone.tools.find((t) => t.name === 'greet')).toBeDefined()
    })

    it('McpClient passed in tools is propagated to the clone (unconnected)', async () => {
      const transport = {
        start: async () => {},
        send: async () => {},
        close: async () => {},
      }
      const client = new McpClient({ transport: transport as never })
      const fakeMcpTool = new McpTool({
        name: 'remote_search',
        description: 'remote',
        inputSchema: { type: 'object', properties: {} },
        client,
      })
      vi.spyOn(client, 'listTools').mockResolvedValue([fakeMcpTool])
      vi.spyOn(McpClient.prototype, 'addToolsChangedListener').mockImplementation(() => () => {})

      const template = new Agent({
        model: new MockMessageModel().addTurn({ type: 'textBlock', text: 'ok' }),
        tools: [client],
        printer: false,
      })
      // Template never initialized.
      const clone = template.clone()
      // Drive the clone through one stream so initialize() runs and resolves MCP tools.
      await collectGenerator(clone.stream('hello'))
      expect(clone.tools.map((t) => t.name)).toContain('remote_search')
    })
  })

  describe('plugins', () => {
    it('original plugins are propagated', async () => {
      const initAgentSpy = vi.fn()
      const plugin: Plugin = { name: 'p', initAgent: initAgentSpy }
      const template = new Agent({
        model: new MockMessageModel().addTurn({ type: 'textBlock', text: 'ok' }),
        plugins: [plugin],
        printer: false,
      })
      const clone = template.clone()
      await collectGenerator(clone.stream('hello'))
      // initAgent should have been called once on the clone (template was never initialised here)
      expect(initAgentSpy).toHaveBeenCalledTimes(1)
      expect(initAgentSpy.mock.calls[0]?.[0]).toBe(clone)
    })

    it('additionalPlugins are appended', async () => {
      const initAgentSpy1 = vi.fn()
      const plugin1: Plugin = { name: 'p1', initAgent: initAgentSpy1 }
      const initAgentSpy2 = vi.fn()
      const plugin2: Plugin = { name: 'p2', initAgent: initAgentSpy2 }
      const template = new Agent({
        model: new MockMessageModel().addTurn({ type: 'textBlock', text: 'ok' }),
        plugins: [plugin1],
        printer: false,
      })
      const clone = template.clone({ additionalPlugins: [plugin2] })
      await collectGenerator(clone.stream('hello'))
      expect(initAgentSpy1).toHaveBeenCalledTimes(1)
      expect(initAgentSpy2).toHaveBeenCalledTimes(1)
    })

    it('additionalPlugins factories are invoked once per clone', async () => {
      const factory = vi.fn(() => ({ name: 'p', initAgent: vi.fn() }) satisfies Plugin)
      const template = new Agent({
        model: new MockMessageModel().addTurn({ type: 'textBlock', text: 'ok' }),
        printer: false,
      })
      const clone1 = template.clone({ additionalPlugins: [factory] })
      const clone2 = template.clone({ additionalPlugins: [factory] })
      await collectGenerator(clone1.stream('hi'))
      await collectGenerator(clone2.stream('hi'))
      expect(factory).toHaveBeenCalledTimes(2)
      // Distinct instances were produced for each clone.
      expect(factory.mock.results[0]!.value).not.toBe(factory.mock.results[1]!.value)
    })
  })

  describe('hooks', () => {
    it('addHook callbacks are not propagated to clone', async () => {
      const template = new Agent({
        model: new MockMessageModel().addTurn({ type: 'textBlock', text: 'ok' }),
        printer: false,
      })
      const beforeInvocationSpy = vi.fn()
      template.addHook(BeforeInvocationEvent, beforeInvocationSpy)
      const clone = template.clone()
      await collectGenerator(clone.stream('hi'))
      expect(beforeInvocationSpy).not.toHaveBeenCalled()
    })
  })

  describe('conversation manager', () => {
    it('does not reuse the template conversation manager', () => {
      const template = new Agent({
        model: new MockMessageModel(),
        printer: false,
        conversationManager: new SlidingWindowConversationManager({ windowSize: 5 }),
      })
      const clone = template.clone()
      const tplCm = (template as unknown as { _conversationManager: unknown })._conversationManager
      const cloneCm = (clone as unknown as { _conversationManager: unknown })._conversationManager
      expect(cloneCm).not.toBe(tplCm)
    })

    it('honours conversationManager override', () => {
      const template = new Agent({ model: new MockMessageModel(), printer: false })
      const overrideCm = new SlidingWindowConversationManager({ windowSize: 7 })
      const clone = template.clone({ overrides: { conversationManager: overrideCm } })
      expect((clone as unknown as { _conversationManager: unknown })._conversationManager).toBe(overrideCm)
    })

    it('rejects conversationManager override on stateful model', () => {
      const template = new Agent({ model: new StatefulMockModel(), printer: false })
      const cm = new SlidingWindowConversationManager({ windowSize: 7 })
      expect(() => template.clone({ overrides: { conversationManager: cm } })).toThrow(/stateful model/)
    })
  })

  describe('session manager', () => {
    function fakeSessionManager(sessionId: string): SessionManager {
      return new SessionManager({
        sessionId,
        storage: {
          snapshot: { put: async () => {}, get: async () => null, list: async () => [], delete: async () => {} },
        } as never,
      })
    }

    it('not inherited from the template by default', () => {
      const sm = fakeSessionManager('s1')
      const template = new Agent({ model: new MockMessageModel(), sessionManager: sm, printer: false })
      const clone = template.clone()
      expect(clone.sessionManager).toBeUndefined()
    })

    it('honours sessionManager override', () => {
      const sm = fakeSessionManager('s-clone')
      const template = new Agent({ model: new MockMessageModel(), printer: false })
      const clone = template.clone({ overrides: { sessionManager: sm } })
      expect(clone.sessionManager).toBe(sm)
    })
  })

  describe('printer', () => {
    it('defaults printer to false on the clone', () => {
      // Template defaults to true (no explicit `printer: false`).
      const template = new Agent({ model: new MockMessageModel() })
      const clone = template.clone()
      expect((clone as unknown as { _printer: unknown })._printer).toBeUndefined()
    })

    it('honours printer override', () => {
      const template = new Agent({ model: new MockMessageModel(), printer: false })
      const clone = template.clone({ overrides: { printer: true } })
      expect((clone as unknown as { _printer: unknown })._printer).toBeDefined()
    })
  })

  describe('concurrent invocation', () => {
    it('two clones can stream concurrently while the template stays idle', async () => {
      const model1 = new MockMessageModel().addTurn({ type: 'textBlock', text: 'a' })
      const model2 = new MockMessageModel().addTurn({ type: 'textBlock', text: 'b' })
      const template1 = new Agent({ model: model1, printer: false })
      const template2 = new Agent({ model: model2, printer: false })
      const clone1 = template1.clone()
      const clone2 = template2.clone()
      const [r1, r2] = await Promise.all([collectGenerator(clone1.stream('q1')), collectGenerator(clone2.stream('q2'))])
      expect(r1.result.stopReason).toBe('endTurn')
      expect(r2.result.stopReason).toBe('endTurn')
    })
  })

  describe('initialization timing', () => {
    it('clone has its own _initialized flag', () => {
      const template = new Agent({ model: new MockMessageModel(), printer: false })
      const clone = template.clone()
      expect((clone as unknown as { _initialized: boolean })._initialized).toBe(false)
    })

    it('clone has fresh interrupt state', () => {
      const template = new Agent({ model: new MockMessageModel(), printer: false })
      const clone = template.clone()
      const tplInt = (template as unknown as { _interruptState: unknown })._interruptState
      const cloneInt = (clone as unknown as { _interruptState: unknown })._interruptState
      expect(cloneInt).not.toBe(tplInt)
    })

    it('clone has its own AbortController', () => {
      const template = new Agent({ model: new MockMessageModel(), printer: false })
      const clone = template.clone()
      expect(clone.cancelSignal).not.toBe(template.cancelSignal)
    })
  })
})
