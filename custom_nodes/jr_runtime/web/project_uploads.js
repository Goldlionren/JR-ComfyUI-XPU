// ComfyUI's default upload target is the input root. Only our project subfolder is writable.
import { api } from "../../scripts/api.js";

const fetchApi = api.fetchApi;
api.fetchApi = function (route, options, ...rest) {
    const form = options?.body;
    if ((route === "/upload/image" || route === "/upload/mask") &&
        form instanceof FormData && (!form.get("type") || form.get("type") === "input") &&
        !form.get("subfolder")) {
        form.set("subfolder", "JR-ComfyUI-XPU");
    }
    return fetchApi.call(this, route, options, ...rest);
};
