import { Show } from 'solid-js';

const ErrorLine = (props: { message: string | null }) => (
  <Show when={props.message}>{(message) => <p class="text-sm text-red-600 dark:text-red-400">{message()}</p>}</Show>
);

export default ErrorLine;
