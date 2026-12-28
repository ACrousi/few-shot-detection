// Keep the API's diagnostic messages intact for other clients.
function userMessage(message) {
  if (/is loading|^Loading /i.test(message)) return 'Recognition is starting. Please try again shortly.';
  if (/SAM3 region/i.test(message)) return 'Check the detection area dimensions and center coordinates.';
  if (/detection_interval/.test(message)) return 'Enter a detection interval of 0 seconds or more.';
  if (/box_threshold|SAM3 score threshold/i.test(message)) return 'Enter a detection threshold between 0 and 1.';
  if (/recognition_threshold/.test(message)) return 'Enter a matching threshold between 0 and 1.';
  if (/prompt|class names/i.test(message)) return 'Enter 1–4 object names separated by commas, up to 1,000 characters in total.';
  if (/SAM3|DINOv3/i.test(message)) return 'Recognition is unavailable. Try again or check System Information on the recognition page.';
  if (message === 'Case does not exist.') return 'Label not found. Refresh the list and select a label.';
  return message.replace(/gallery ZIP/gi, 'library ZIP').replace(/image manager/gi, 'Image Library');
}
