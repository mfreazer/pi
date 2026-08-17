/**
 * Context Mesh example.
 *
 * Demonstrates compact agent-to-agent messages with lazy, addressable context.
 * A parent agent sends only { task, summary, contextRef } to a real Pi child
 * process. The child must call query_context(contextRef) when it needs details.
 */

import { spawn } from "node:child_process";
import { existsSync, readFileSync } from "node:fs";
import { join } from "node:path";
import { fileURLToPath } from "node:url";
import type { AgentToolResult } from "@earendil-works/pi-agent-core";
import type { Message } from "@earendil-works/pi-ai";
import {
	type ExtensionAPI,
	type ExtensionContext,
	getAgentDir,
	type SessionEntry,
	type SessionHeader,
} from "@earendil-works/pi-coding-agent";
import { type Static, Type } from "typebox";

const REGISTRY_ENV = "PI_CONTEXT_MESH_REGISTRY";
const TRACE_ENV = "PI_CONTEXT_MESH_TRACE";
const SESSION_REF_RE = /^ctx:pi-session:([^#]+)#(leaf|entry):(.+)$/;

type MeshMessage = {
	sender: string;
	receiver: string;
	summary: string;
	contextRef: string;
};

type SessionFile = {
	header: SessionHeader;
	entries: SessionEntry[];
};

type SessionRegistry = Record<string, string>;

type MessageEndJsonEvent = { type: "message_end"; message?: Message };
type EntryAppendedJsonEvent = { type: "entry_appended"; entry?: SessionEntry };
type JsonEvent = SessionHeader | MessageEndJsonEvent | EntryAppendedJsonEvent | { type: string };

function isSessionHeader(event: JsonEvent): event is SessionHeader {
	return event.type === "session" && "id" in event && typeof event.id === "string";
}

function isEntryAppendedEvent(event: JsonEvent): event is EntryAppendedJsonEvent {
	return event.type === "entry_appended";
}

function isMessageEndEvent(event: JsonEvent): event is MessageEndJsonEvent {
	return event.type === "message_end";
}

function parseRegistry(raw: string | undefined): SessionRegistry {
	if (!raw) return {};
	const parsed = JSON.parse(raw) as unknown;
	if (!parsed || typeof parsed !== "object" || Array.isArray(parsed)) return {};
	const registry: SessionRegistry = {};
	for (const [key, value] of Object.entries(parsed)) {
		if (typeof value === "string") registry[key] = value;
	}
	return registry;
}

function readSessionFile(filePath: string): SessionFile {
	const lines = readFileSync(filePath, "utf8")
		.split("\n")
		.map((line) => line.trim())
		.filter(Boolean);
	const parsed = lines.map((line) => JSON.parse(line) as SessionHeader | SessionEntry);
	const header = parsed.find((entry): entry is SessionHeader => entry.type === "session");
	if (!header) throw new Error(`session header not found in ${filePath}`);
	return { header, entries: parsed.filter((entry): entry is SessionEntry => entry.type !== "session") };
}

function getPathToEntry(entries: SessionEntry[], leafId: string): SessionEntry[] {
	const byId = new Map(entries.map((entry) => [entry.id, entry]));
	const path: SessionEntry[] = [];
	let current = byId.get(leafId);
	while (current) {
		path.push(current);
		current = current.parentId ? byId.get(current.parentId) : undefined;
	}
	return path.reverse();
}

function stringifyContext(entries: SessionEntry[]): string {
	return entries.map((entry) => JSON.stringify(entry)).join("\n");
}

function getSessionRef(sessionId: string, kind: "leaf" | "entry", entryId: string): string {
	return `ctx:pi-session:${sessionId}#${kind}:${entryId}`;
}

function resolveContextRef(registry: SessionRegistry, contextRef: string): string {
	const match = contextRef.match(SESSION_REF_RE);
	if (!match) throw new Error(`unsupported contextRef: ${contextRef}`);
	const [, sessionId, kind, entryId] = match;
	const filePath = registry[sessionId];
	if (!filePath) throw new Error(`session ${sessionId} is not registered`);
	if (!existsSync(filePath)) throw new Error(`session file does not exist: ${filePath}`);
	const session = readSessionFile(filePath);
	if (kind === "entry") {
		const entry = session.entries.find((candidate) => candidate.id === entryId);
		if (!entry) throw new Error(`entry ${entryId} not found in session ${sessionId}`);
		return stringifyContext([entry]);
	}
	return stringifyContext(getPathToEntry(session.entries, entryId));
}

function getLastAssistantText(messages: Message[]): string {
	for (let i = messages.length - 1; i >= 0; i--) {
		const message = messages[i];
		if (message.role !== "assistant") continue;
		const text = message.content.find((part) => part.type === "text");
		if (text?.type === "text") return text.text;
	}
	return "";
}

function getPiInvocation(args: string[]): { command: string; args: string[] } {
	const currentScript = process.argv[1];
	if (currentScript && existsSync(currentScript) && !currentScript.startsWith("/$bunfs/root/")) {
		return { command: process.execPath, args: [currentScript, ...args] };
	}
	return { command: "pi", args };
}

const DispatchChildParams = Type.Object({
	receiver: Type.String({ description: "Child agent name passed to --agent." }),
	task: Type.String({ description: "Task for the child agent." }),
	summary: Type.String({ description: "Compact summary of the parent context. Do not include hidden details." }),
});

type DispatchChildParams = Static<typeof DispatchChildParams>;

export default function contextMeshExtension(pi: ExtensionAPI) {
	const registry = parseRegistry(process.env[REGISTRY_ENV]);

	pi.registerTool({
		name: "query_context",
		label: "Query context",
		description: "Resolve a ctx:pi-session:<session-id>#leaf:<entry-id> or #entry:<entry-id> reference lazily.",
		parameters: Type.Object({ contextRef: Type.String() }),
		execute: async (_toolCallId, params: { contextRef: string }) => {
			const content = resolveContextRef(registry, params.contextRef);
			if (process.env[TRACE_ENV]) {
				process.stderr.write(
					`context-mesh query_context ${params.contextRef} bytes=${Buffer.byteLength(content)}\n`,
				);
			}
			return { content: [{ type: "text", text: content }], details: { contextRef: params.contextRef } };
		},
	});

	pi.registerTool({
		name: "dispatch_child",
		label: "Dispatch child",
		description: "Send a compact MeshMessage to a real Pi child process and return only its summary and contextRef.",
		parameters: DispatchChildParams,
		execute: async (_toolCallId, params: DispatchChildParams, signal, _onUpdate, ctx: ExtensionContext) => {
			const parentLeafId = ctx.sessionManager.getLeafId();
			if (!parentLeafId) throw new Error("parent session has no leaf entry");
			const parentSessionId = ctx.sessionManager.getSessionId();
			const parentSessionFile = ctx.sessionManager.getSessionFile();
			if (!parentSessionFile) throw new Error("parent session file is unavailable");
			registry[parentSessionId] = parentSessionFile;
			const message: MeshMessage = {
				sender: parentSessionId,
				receiver: params.receiver,
				summary: params.summary,
				contextRef: getSessionRef(parentSessionId, "leaf", parentLeafId),
			};
			const childPrompt = [
				"You are a Context Mesh child Pi agent.",
				"You received a compact MeshMessage. Use query_context(contextRef) if the task needs facts not present in the summary.",
				"Do not assume hidden context was copied into this prompt.",
				`MeshMessage: ${JSON.stringify(message)}`,
				`Task: ${params.task}`,
				"Return a concise summary of the result.",
			].join("\n");
			const args = [
				"--mode",
				"json",
				"-p",
				"--agent",
				params.receiver,
				"--extension",
				fileURLToPath(import.meta.url),
				childPrompt,
			];
			const childRegistry = JSON.stringify(registry);
			const result = await runChild(args, ctx.cwd, { ...process.env, [REGISTRY_ENV]: childRegistry }, signal);
			if (result.sessionId && result.sessionFile && result.leafId) {
				registry[result.sessionId] = result.sessionFile;
			}
			const contextRef =
				result.sessionId && result.leafId ? getSessionRef(result.sessionId, "leaf", result.leafId) : undefined;
			const summary = getLastAssistantText(result.messages) || result.stderr || "(no child output)";
			const response: MeshMessage = {
				sender: result.sessionId ?? params.receiver,
				receiver: parentSessionId,
				summary,
				contextRef: contextRef ?? "ctx:pi-session:unknown#leaf:unknown",
			};
			return {
				content: [{ type: "text", text: response.summary }],
				details: { message: response, exitCode: result.exitCode, stderr: result.stderr },
			} satisfies AgentToolResult<{ message: MeshMessage; exitCode: number; stderr: string }>;
		},
	});
}

async function runChild(
	args: string[],
	cwd: string,
	env: NodeJS.ProcessEnv,
	signal: AbortSignal | undefined,
): Promise<{
	exitCode: number;
	messages: Message[];
	stderr: string;
	sessionId?: string;
	sessionFile?: string;
	leafId?: string;
}> {
	return await new Promise((resolve) => {
		const invocation = getPiInvocation(args);
		const child = spawn(invocation.command, invocation.args, {
			cwd,
			env,
			shell: false,
			stdio: ["ignore", "pipe", "pipe"],
		});
		const messages: Message[] = [];
		let stderr = "";
		let buffer = "";
		let sessionId: string | undefined;
		let sessionFile: string | undefined;
		let leafId: string | undefined;
		const processLine = (line: string) => {
			if (!line.trim()) return;
			let event: JsonEvent;
			try {
				event = JSON.parse(line) as JsonEvent;
			} catch {
				return;
			}
			if (isSessionHeader(event)) {
				sessionId = event.id;
				sessionFile = join(getAgentDir(), "sessions", `${event.id}.jsonl`);
			} else if (isEntryAppendedEvent(event) && event.entry) {
				leafId = event.entry.id;
			} else if (isMessageEndEvent(event) && event.message) {
				messages.push(event.message);
			}
		};
		child.stdout.on("data", (data) => {
			buffer += data.toString();
			const lines = buffer.split("\n");
			buffer = lines.pop() ?? "";
			for (const line of lines) processLine(line);
		});
		child.stderr.on("data", (data) => {
			stderr += data.toString();
		});
		child.on("close", (code) => {
			if (buffer.trim()) processLine(buffer);
			resolve({ exitCode: code ?? 0, messages, stderr, sessionId, sessionFile, leafId });
		});
		child.on("error", (error) => {
			stderr += error.message;
			resolve({ exitCode: 1, messages, stderr, sessionId, sessionFile, leafId });
		});
		if (signal) {
			const abort = () => child.kill("SIGTERM");
			if (signal.aborted) abort();
			else signal.addEventListener("abort", abort, { once: true });
		}
	});
}
