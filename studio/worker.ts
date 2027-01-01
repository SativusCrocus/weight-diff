import { analyse } from "./analyse";
self.onmessage = async ({ data }) => {
  try {
    self.postMessage(await analyse(...data));
  } catch (e) {
    self.postMessage({
      error:
        e instanceof TypeError
          ? "Cannot read this file. Check its format and encoding."
          : e.message,
    });
  }
};
