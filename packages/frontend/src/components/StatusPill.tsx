interface StatusPillProps {
  model: string | null;
  online: boolean;
}

/** Header pill: the top-ranked candidate, or a red notice when the API is down. */
const StatusPill = (props: StatusPillProps) => (
  <span
    class={props.online ? 'text-xs text-neutral-500 dark:text-neutral-400' : 'text-xs text-red-600 dark:text-red-400'}
  >
    {props.online ? (props.model ?? 'API online') : 'API offline'}
  </span>
);

export default StatusPill;
