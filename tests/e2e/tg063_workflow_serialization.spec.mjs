import { expect, test } from "@playwright/test";
import { readFile } from "node:fs/promises";
import path from "node:path";

const NODE_NAME = "TranslateGemma";
const RESTORE_SETTING = "Comfy.Workflow.NamedValuesRestore";
const CONTROL_WIDGET = "keep_model_loaded";
const FRONTEND_VERSION = process.env.COMFYUI_TEST_FRONTEND_VERSION;
const WORKFLOW_FILES = [
	"basic_text_translation.json",
	"external_text_override_template.json",
	"chinese_conversion_only.json",
	"image_translation_explicit_source.json",
	"long_text_segmented.json",
];

async function loadWorkflows() {
	return Promise.all(
		WORKFLOW_FILES.map(async (name) => {
			const raw = await readFile(path.resolve("example_workflows", name), "utf8");
			return { name, workflow: JSON.parse(raw) };
		})
	);
}

async function waitForComfyApp(page) {
	await page.waitForFunction(
		() =>
			Boolean(
				globalThis.comfyAPI?.app?.app?.graph &&
				globalThis.LiteGraph?.registered_node_types?.TranslateGemma
			),
		null,
		{ timeout: 30_000 }
	);
}

async function readRestoreSetting(page) {
	return page.evaluate(
		(settingId) => globalThis.comfyAPI.app.app.ui.settings.getSettingValue(settingId),
		RESTORE_SETTING
	);
}

async function setRestoreMode(page, named) {
	await page.evaluate(
		async ({ id, value }) => {
			await globalThis.comfyAPI.app.app.ui.settings.setSettingValueAsync(id, value);
		},
		{ id: RESTORE_SETTING, value: named }
	);
	await waitForRestoreMode(page, named);
}

async function waitForRestoreMode(page, named) {
	await page.waitForFunction(
		({ id, value }) =>
			globalThis.comfyAPI.app.app.ui.settings.getSettingValue(id) === value &&
			globalThis.LiteGraph.namedValuesRestore === value,
		{ id: RESTORE_SETTING, value: named },
		{ timeout: 15_000 }
	);
}

async function roundTripDetachedNodes(page, nodes) {
	return page.evaluate((payloads) => {
		const graph = globalThis.comfyAPI.app.app.graph;
		const originalNodes = [...graph._nodes];
		const fixtures = payloads.map(({ name, data }) => {
			const node = globalThis.LiteGraph.createNode("TranslateGemma");
			if (!node) throw new Error("TranslateGemma node type is not registered.");
			if (node.graph) throw new Error("Validation requires a detached node.");
			node.configure(structuredClone(data));
			const widgets = node.widgets.filter((widget) => widget.serialize !== false);
			const serialized = node.serialize();
			return {
				name,
				widgetNames: widgets.map((widget) => widget.name),
				widgetValues: widgets.map((widget) => widget.value),
				serializedPositional: serialized.widgets_values,
				serializedNamed: serialized.widgets_values_named,
			};
		});
		return {
			fixtures,
			activeGraphPreserved:
				graph === globalThis.comfyAPI.app.app.graph &&
				graph._nodes.length === originalNodes.length &&
				originalNodes.every((node, index) => graph._nodes[index] === node),
		};
	}, nodes);
}

test("workflow round-trip preserves values in both positional and named restore modes", async ({
	page,
	request,
}) => {
	test.setTimeout(120_000);
	const workflows = await loadWorkflows();
	const forbiddenWrites = [];
	page.on("request", (outgoing) => {
		if (
			["POST", "PUT", "PATCH", "DELETE"].includes(outgoing.method()) &&
			/(?:\/prompt|\/userdata\/.*workflow)/i.test(outgoing.url())
		) {
			forbiddenWrites.push(new URL(outgoing.url()).pathname);
		}
	});

	const objectInfoResponse = await request.get(`/api/object_info/${NODE_NAME}`);
	expect(objectInfoResponse.ok()).toBeTruthy();
	const objectInfo = (await objectInfoResponse.json())[NODE_NAME];
	expect(objectInfo).toBeTruthy();
	const liveInputNames = [
		...Object.keys(objectInfo.input.required),
		...Object.keys(objectInfo.input.optional),
	];

	await page.goto("/", { waitUntil: "domcontentloaded" });
	await waitForComfyApp(page);
	expect(await page.evaluate(() => globalThis.__COMFYUI_FRONTEND_VERSION__)).toBe(
		FRONTEND_VERSION
	);

	const nodes = workflows.map(({ name, workflow }) => ({ name, data: workflow.nodes[0] }));
	for (const { name, data } of nodes) {
		expect(data.inputs.map((input) => input.name), name).toEqual(liveInputNames);
	}
	const control = structuredClone(nodes[0].data);
	const originalValue = control.widgets_values_named[CONTROL_WIDGET];
	expect(typeof originalValue).toBe("boolean");
	control.widgets_values_named[CONTROL_WIDGET] = !originalValue;

	const originalMode = await readRestoreSetting(page);
	expect(typeof originalMode).toBe("boolean");
	const results = [];
	try {
		for (const named of [false, true]) {
			await test.step(named ? "Named restore" : "Positional restore", async () => {
				await setRestoreMode(page, named);
				const probe = await roundTripDetachedNodes(page, [
					{ name: "Restore mode control", data: control },
				]);
				expect(probe.activeGraphPreserved).toBe(true);
				const [sample] = probe.fixtures;
				const index = sample.widgetNames.indexOf(CONTROL_WIDGET);
				expect(index).toBeGreaterThanOrEqual(0);
				expect(sample.widgetValues[index]).toBe(named ? !originalValue : originalValue);

				const result = await roundTripDetachedNodes(page, nodes);
				expect(result.activeGraphPreserved).toBe(true);
				for (const [index, fixture] of result.fixtures.entries()) {
					const { data } = nodes[index];
					expect(fixture.widgetNames, fixture.name).toEqual(Object.keys(data.widgets_values_named));
					expect(fixture.widgetValues, fixture.name).toEqual(data.widgets_values);
					expect(fixture.serializedPositional, fixture.name).toEqual(data.widgets_values);
					expect(fixture.serializedNamed, fixture.name).toEqual(data.widgets_values_named);
				}
				results.push(result.fixtures);
			});
		}
		expect(results[0]).toEqual(results[1]);
	} finally {
		await test.step("Restore and read back the original workflow setting", async () => {
			await setRestoreMode(page, originalMode);
			await page.reload({ waitUntil: "domcontentloaded" });
			await waitForComfyApp(page);
			await waitForRestoreMode(page, originalMode);
			expect(forbiddenWrites).toEqual([]);
		});
	}
});
