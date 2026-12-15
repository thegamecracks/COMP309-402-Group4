interface LabelPillProps {
  name: string;
  /** Whether the row carries this label. */
  on: boolean;
  /** Whether this is the label the top-ranked candidate predicts. */
  active?: boolean;
}

/**
 * One true label as a pill: filled when the row carries it, ringed when it is the label
 * the panel is answering for.
 */
const LabelPill = (props: LabelPillProps) => (
  <span
    class={[
      'rounded px-1 text-[10px] font-medium',
      props.on ? 'bg-blue-600 text-white' : 'bg-neutral-200 text-neutral-500 dark:bg-neutral-800 dark:text-neutral-400',
      props.active ? 'ring-1 ring-blue-400' : '',
    ]}
  >
    {props.name}
  </span>
);

export default LabelPill;
