const { spawn } = require("node:child_process");
const { isAbsolute } = require("node:path");

const executable = process.argv[2];
if (!executable || !isAbsolute(executable)) {
  console.error("Select the absolute path to the Chatty executable.");
  process.exit(1);
}
const child = spawn(executable, ["mcp"], { stdio: "inherit", windowsHide: true });
child.on("error", (error) => {
  console.error(error.message);
  process.exitCode = 1;
});
child.on("exit", (code) => { process.exitCode = code ?? 1; });
for (const signal of ["SIGINT", "SIGTERM"]) {
  process.on(signal, () => { child.kill(signal); });
}
