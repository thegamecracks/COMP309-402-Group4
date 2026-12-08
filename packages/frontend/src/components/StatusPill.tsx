interface StatusPillProps {
  model: string | null;
}

/** Header pill: the loaded model file, or a red notice when the API is down. */
const StatusPill = (props: StatusPillProps) => (
  <span
    class={props.model ? 'text-xs text-neutral-500 dark:text-neutral-400' : 'text-xs text-red-600 dark:text-red-400'}
  >
    {props.model ?? 'API offline'}
  </span>
);

export default StatusPill;
