interface RequestPreviewProps {
  json: string;
}

/** The request body the next Predict sends; the scaffold takes the feature values as a list. */
const RequestPreview = (props: RequestPreviewProps) => (
  <pre class="mt-auto overflow-x-auto rounded-md bg-neutral-100 p-2 text-[10px] leading-snug text-neutral-600 dark:bg-neutral-900 dark:text-neutral-400">
    {props.json}
  </pre>
);

export default RequestPreview;
